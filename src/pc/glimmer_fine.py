#!/usr/bin/env python3
"""「清書」用のファイルを作る (src/gpu/fine.c が読む)。GPU は今までどおり FFN の全部の部品をあらく計算する。CPU は、そのあと (次の層の注意を GPU が計算している間) に、
単語ごとに誤差が大きそうな数千個の部品だけ、GPU の重みに足りない分を読んで、答えのずれを直す。
 - gate と up: 元の重み − GPU の重み を 1bit (±倍率) に丸めたもの。丸めのずれを、まだ丸めていない列に回して、入力と掛けたときのずれを小さくする (GPTQ と同じやり方)
 - down: 2bit。出口の大きさの倍率 (post_ffw_norm) を掛けて、回転したもの
 - どちらも、GPU と同じ回転 (符号 → 128個ずつのアダマール変換) をかけた入力・出力で使う
部品の選び方: gate と up の誤差の大きさの平均から、部品ごとに出力の誤差を予想して、しきい値 (TR_K 個になるように決める) 以上のものを選ぶ。
TR_BASE=V170 TR_NAME=F170 TR_K=4000 (「,」で並べると、賢さの見積もりはそれぞれについて出す。ファイルに書くしきい値は、はじめのもの)。できるもの: glimmer/llama-r/muse-fine-<名前>.bin、loop/fine-result.json"""
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_attr import open_
from glimmer_eval import load
import glimmer_lab as lab, glimmer_remake as rmk
from glimmer_ora import hadamard

BASE, NAME, KS = env("TR_BASE", "V170"), env("TR_NAME", "F170"), [int(x) for x in env("TR_K", "4000").split(",")]
L0, MORE, DAMP = int(env("TR_L0", "11")), int(env("TR_TOKENS", "60000")), float(env("TR_DAMP", "0.03"))
ROW = 64 + 832 * 2 + 1664  # 1つの部品: 倍率 (gate, up, down) と空き、gate 1bit、up 1bit、down 2bit
FILE, RES = G / "llama-r" / f"muse-fine-{NAME}.bin", ROOT / "loop" / "fine-result.json"
had = lab.had


def factor(H):
    """入力の関係 H (回転ずみ) から、ずれを回すときの係数。大きく動く列 (128個ごと) から順に丸める"""
    d = H.diagonal().view(-1, 128).mean(1); p = (d.argsort(descending=True)[:, None] * 128 + torch.arange(128, device=DEV)).reshape(-1); A = H[p][:, p]; A.diagonal().add_(DAMP * float(H.diagonal().mean()))
    return p, torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(A)), upper=True)


def one(W, fac):
    """行ごとの倍率つきの ±1 に丸める。返り値: 符号 (1 なら +)、倍率"""
    p, U = fac; W = W[:, p].contiguous(); s = W.abs().mean(1); B = torch.empty(W.shape, dtype=torch.bool, device=DEV); n = W.shape[1]
    for i in range(0, n, 128):
        w, Er, u = W[:, i:i + 128].clone(), torch.empty((len(W), 128), device=DEV), U[i:i + 128, i:i + 128]
        for c in range(128):
            b = w[:, c] >= 0; B[:, i + c] = b; e = (w[:, c] - torch.where(b, s, -s)) / u[c, c]; Er[:, c] = e
            if c < 127:
                w[:, c + 1:] -= e[:, None] * u[c, c + 1:]
        if i + 128 < n:
            W[:, i + 128:] -= Er @ U[i:i + 128, i + 128:]
    R = torch.empty_like(B); R[:, p] = B; return R, s


def two(X):  # 行ごとの倍率つきの 2bit (-1.5 -0.5 0.5 1.5)。返り値: 0〜3、倍率
    r, best = X.pow(2).mean(1).sqrt(), None
    for k in range(12):
        s = r * (.8 + .5 * k / 11); q = (X / s[:, None] + 1.5).round().clamp(0, 3); v = q - 1.5; a, b = (v * X).sum(1), (v * v).sum(1); e = -a * a / b; o = (e, a / b, q.to(torch.uint8))
        best = o if best is None else (torch.minimum(e, best[0]), torch.where(e < best[0], o[1], best[1]), torch.where((e < best[0])[:, None], o[2], best[2]))
    return best[2], best[1]


def bits1(b):  # i 番目の重み → i//8 バイト目の (i%8) bit 目
    return (b.view(len(b), -1, 8).to(torch.uint8) << torch.arange(8, device=DEV, dtype=torch.uint8)).sum(-1).to(torch.uint8)


def bits2(q):  # 128個ごとに32バイト。32k+b 番目の重み → b バイト目の 2k bit 目
    v = q.view(len(q), -1, 4, 32); return (v[:, :, 0] | v[:, :, 1] << 2 | v[:, :, 2] << 4 | v[:, :, 3] << 6).reshape(len(q), -1)


class Fine:
    """1層分の計算 (src/gpu/fine.c と同じ)"""

    def __init__(self, c):
        self.c = c; pm = lambda b: (b.float() * 2 - 1).to(BF); self.g, self.u, self.d = pm(c["bg"]), pm(c["bu"]), ((c["qd"].float() - 1.5) * c["td"][:, None]).T.to(BF)

    def score(self, a, u):  # 予想した誤差の大きさの2乗
        s = torch.sigmoid(a); return ((s + a * s * (1 - s)) * u) ** 2 * self.c["ca"] + F.silu(a) ** 2 * self.c["cu"]

    def run(self, y, a, u, tau):
        """y: FFN の入力、a と u: GPU の gate と up の答え。返り値: down の出力を大きさ 1 にそろえる前の単位での直し (post_ffw_norm を掛けたあと)"""
        c = self.c; m = self.score(a, u) >= tau; q = (had(y * rmk.SG[E], 1) / c["dy"]).round().clamp(-127, 127); a1 = a + lin(q, self.g) * (c["tg"] * c["dy"]); u1 = u + lin(q, self.u) * (c["tu"] * c["dy"])
        return had(lin((F.silu(a1) * u1 - F.silu(a) * u) * m, self.d), 1) * rmk.SG[E], m


def make(l, H, T8, A, g, ys):
    """H: 回転した入力の関係。ys: 入力の見本"""
    nm = lambda x: f"blk.{l}.{x}.weight"; SG, pn = rmk.SG[E], g["post_ffw_norm"]; fac = factor(H); c, r = {}, {}
    for x, k in (("ffn_gate", "g"), ("ffn_up", "u")):
        d = had((T8.w(nm(x)).float() - load(A, nm(x)).float()) * SG, 1); v0 = ((d @ H) * d).sum(1); b, s = one(d, fac); e = d - torch.where(b, s[:, None], -s[:, None]); v1 = ((e @ H) * e).sum(1)
        c.update({"b" + k: b, "t" + k: s, "v" + k: v0}); r[x] = [round(float(v0.mean()), 5), round(float(v1.mean() / v0.mean()), 4)]; del d, e, b; free()
    d = (T8.w(nm("ffn_down")).float() * pn[:, None]).T.contiguous(); dwn = (d ** 2).sum(1); d = had(d * SG, 1); q, t = two(d); r["ffn_down"] = round(float((((q.float() - 1.5) * t[:, None] - d) ** 2).sum() / (d ** 2).sum()), 4); c.update(qd=q, td=t); del d
    t = had(ys * SG, 1).abs(); c["dy"] = float(torch.quantile(t.view(-1)[:: max(1, t.numel() // 4000000)], .99999)) / 120; c["ca"], c["cu"] = dwn * c.pop("vg"), dwn * c.pop("vu"); free(); return c, r


def main():
    begin(); lab.HAD = hadamard(DEV); rmk.signs(); from glimmer_calib import mix
    z = np.load(DATA); keep, tiny = z["keep"], int(env("V2_TEST", "0")) > 0; ev, val = Docs(z, "ev", pick=np.array([0, 1, 20, 21]) if tiny else None), Docs(z, "val", pick=np.array([0, 9]) if tiny else None)
    cal = [Docs(z, "cal", pick=np.arange(4) if tiny else None)] + mix(MORE, 1, tiny); T8, A = Gguf(Q8), open_(BASE, Gguf(Q8)); SG = rmk.SG[E]
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep)); uni = np.unique(np.concatenate([d.ids.ravel() for d in (ev, val, *cal)])); small = A.t["token_embd.weight"][0][1] == len(keep)
    tab = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni); XC, XS = [d.embed(tab) for d in cal], {k: [d.embed(tab) for d in (val, ev)] for k in KS}; del tab; free()
    nm, t0, LS, late, info = (lambda l, x: f"blk.{l}.{x}.weight"), time.time(), list(range(L0, LAYERS)), {}, []
    say(f"{NAME}: {BASE} の「清書」のファイルを作ります ({LS[0]}〜{LS[-1]}層、手がかり {sum(int(d.n.sum()) for d in cal)}語、1語あたり {KS}個)"); PART = Path(str(FILE) + ".part")
    at0 = 4096; step = (NF * 8 + NF * ROW + 4095) // 4096 * 4096; hd = bytearray(4096); struct.pack_into("<8s5I", hd, 0, b"MUSEFIN1", len(LS), E, NF, ROW, 0)
    f = open(PART, "wb"); f.truncate(at0 + step * len(LS))
    for i, l in enumerate(range(LAYERS)):
        g, w = norms(A, l), {x: load(A, nm(l, x)) for x in AT}
        for X in XC:
            for k in range(len(X)):
                X[k] = att(X[k].to(DEV).float(), g, w).to(BF).to("cpu")
        for s in KS:
            for q, X in enumerate(XS[s]):
                for k in range(len(X)):
                    X[k] = (att(X[k].to(DEV).float(), g, w) + (late.pop((s, q, k)).to(DEV).float() if (s, q, k) in late else 0)).to(BF).to("cpu")
        del w; free(); w = {x: load(A, nm(l, x)).to(BF) for x in FF}; yf = lambda x: rms(x) * g["ffn_norm"]; fi = None
        if l in LS:
            H, n, smp = torch.zeros((E, E), device=DEV), 0, []
            for D, X in zip(cal, XC):
                for k in range(len(X)):
                    y = had(yf(X[k].to(DEV))[D.use(k)] * SG, 1); H.addmm_(y.T, y); n += len(y); smp.append(y[n % 23::23])
            H /= n; ys = had(torch.cat(smp), 1) * SG; del smp; c, r = make(l, H, T8, A, g, ys); del H; free(); fi = Fine(c)
            sc = torch.cat([fi.score(lin(v, w["ffn_gate"]), lin(v, w["ffn_up"])).to(torch.float32).cpu() for v in ys[:3000].split(512)]); v = sc.view(-1); tau = {k: float(torch.topk(v, max(1, int(len(sc) * k)))[0][-1]) for k in KS}; del sc, v
            j = LS.index(l); off = at0 + step * j; struct.pack_into("<IffIQ", hd, 64 + 24 * j, l, tau[KS[0]], c["dy"], 0, off); rows = np.zeros((NF, ROW), np.uint8); rows[:, :12] = torch.stack((c["tg"], c["tu"], c["td"]), 1).cpu().numpy().astype("<f4").view(np.uint8).reshape(NF, 12)
            for a, x in ((64, bits1(c["bg"])), (896, bits1(c["bu"])), (1728, bits2(c["qd"]))):
                rows[:, a:a + x.shape[1]] = x.cpu().numpy()
            f.seek(off); f.write(torch.stack((c["ca"], c["cu"]), 1).cpu().numpy().astype("<f4").tobytes()); f.write(memoryview(rows).cast("B")); info.append({"層": l, "しきい値": tau, **r}); cn = {k: [0., 0] for k in KS}
        for X in XC:
            for k in range(len(X)):
                X[k] = ffn(X[k].to(DEV).float(), g, w).to(BF).to("cpu")
        for s in KS:
            for q, X in enumerate(XS[s]):
                for k in range(len(X)):
                    x = X[k].to(DEV).float()
                    if fi is None:
                        X[k] = ffn(x, g, w).to(BF).to("cpu"); continue
                    o, c_ = [], []
                    for y in yf(x).view(-1, E).split(1024):
                        a, u = lin(y, w["ffn_gate"]), lin(y, w["ffn_up"]); v = lin(F.silu(a) * u, w["ffn_down"]); rr = torch.rsqrt((v ** 2).mean(-1, keepdim=True) + 1e-8); d, m = fi.run(y, a, u, tau[s]); o.append(v * rr * g["post_ffw_norm"]); c_.append(d * rr); cn[s][0] += float(m.sum()); cn[s][1] += len(y)
                    o, c_ = torch.cat(o).view(x.shape), torch.cat(c_).view(x.shape)
                    if l == LAYERS - 1:
                        X[k] = (x + o + c_).to(BF).to("cpu")
                    else:
                        X[k] = (x + o).to(BF).to("cpu"); late[s, q, k] = c_.to(BF).to("cpu")
        if fi is not None:
            say(f"  {l}層 gate のずれ {r['ffn_gate'][0]}→{r['ffn_gate'][1]:.1%} up {r['ffn_up'][0]}→{r['ffn_up'][1]:.1%} down 2bit {r['ffn_down']:.1%}  選んだ数 " + " ".join(f"{k}:{a / b:.0f}" for k, (a, b) in cn.items()) + f"  ({time.time() - t0:.0f}秒、{vram()})"); del c, fi
        del w; free()
    f.seek(0); f.write(hd); f.close(); os.replace(PART, FILE)
    T = torch.load(OUT / "teacher.pt") if not tiny else {"val": XS[KS[0]][0], "ev": XS[KS[0]][1]}; O, on, new = head(T8, keep), T8.w("output_norm.weight"), A.w("output_norm.weight"); J = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    for s in KS:
        a, b = (score(D, X, T[q], on, O, new, pos) for D, X, q in zip((val, ev), XS[s], ("val", "ev"))); J[f"{NAME}|{s}"] = {"選ぶ用": a.tolist(), "文章ごと": b.tolist(), "日本語か": ev.ja.tolist()}; say(f"{NAME} 1語あたり {s}個: 選ぶ用のずれ {a[:, 0].mean():.4f}  採点用 {show(b, ev.ja)}")
    J[f"{NAME}|層"] = info; put(RES, json.dumps(J, ensure_ascii=False)); say(f"できました: {FILE.name} {FILE.stat().st_size / 1e9:.2f}GB ({(time.time() - t0) / 60:.0f}分)")


if __name__ == "__main__":
    main()
