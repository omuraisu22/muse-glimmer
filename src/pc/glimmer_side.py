#!/usr/bin/env python3
"""「あと足し」: 圧縮で残った誤差を、FFN の入力からの直線の式 (R個に縮めて広げる、4bit の2枚の重み) で取り戻す。
「分け合い」の CPU が、手のあいているとき (GPU が次の層の注意を計算しているあいだ) に計算して、次の層の注意のあとで足す (51層の直前と、最後だけは、すぐに足す)。
圧縮したモデルに文章を流しながら、1層ずつ
 (1) CPU が持つ部品の down を、この層の FFN の誤差が一番小さくなるように決め直す (計算の量は変わらない)
 (2) この層の FFN の誤差と、次の層の注意の誤差の合計を、この層の FFN の入力から当てる式を作る
誤差は「同じ入力を、元のモデルの重みで計算した答え」との差。前の層までにたまったずれは取り戻そうとしない (モデルがもともと持つ、ずれを打ち消す力を弱めるため。docs/v120-analysis.md)。
手がかりは、圧縮に使っていない文章。効かせ方 (ならし) は、手がかりにも使わない文章で選ぶ。
TR_BASE のモデルに足して、glimmer/v2/<TR_NAME>/ に置く (GPU の重みは同じもの。cpu.<層>.pt だけが変わる)。とちゅうで止めても、できた層は使い回す。"""
import shutil
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_attr import open_
from glimmer_est import q4
from glimmer_lab import had
import glimmer_remake as re_

BASE, NAME, FRONT = env("TR_BASE", "V200"), env("TR_NAME", "S200"), env("TR_FRONT", "e7")
R, RIDGE, REFIT = int(env("TR_RANK", "1024")), (.01, .03, .1, .3, 1.), env("TR_REFIT", "1") == "1"
TOK, USED = int(env("TR_TOKENS", "170000")), int(env("TR_USED", "240000"))
DIR = OUT / NAME
NOW = LAYERS - int(env("TR_SOON", "2"))  # この層から先の分は、遅らせずにすぐ足す


def side_w(c):
    """あと足しの重み。入力は回転したもの、出力は回転したまま"""
    f = lambda k: c[k].to(DEV).float()
    return {"P": f("qp") * f("sp")[:, None], "M": f("qm") * f("om")[:, None] * f("sm"), "b": f("bm")}


def side(y, w):
    """y: FFN の入力 (回転して int8 に丸めたもの × 目盛り)。返り値: 足す分 (ふつうの向き)"""
    return had((y @ w["P"].T) @ w["M"].T + w["b"], 1) * re_.SG[E] if y.dim() == 2 else side(y.reshape(-1, E), w).view(y.shape)


class Late:
    """「あと足し」の付いたモデルを、ほかの道具で流すときの手伝い。l >= NOW なら、すぐに足す"""

    def __init__(self, A):
        self.f = {}
        for p in getattr(A, "dir", Path("-")).glob("cpu.*.pt"):
            if "qp" in torch.load(p, map_location="cpu"):
                self.f[int(p.name.split(".")[1])] = p

    def load(self, l):
        if l not in self.f:
            return None
        c = torch.load(self.f[l], map_location="cpu"); return dict(side_w(c), dy=c["dy"])

    @staticmethod
    def of(w, x, g):  # x: FFN に入る前の値。返り値: 足す分
        y = rms(x) * g["ffn_norm"]; return side((had((y * re_.SG[E]).view(-1, E), 1) / w["dy"]).round().clamp(-127, 127) * w["dy"], w).view(x.shape)


class Sums:
    """手がかり (0) と確かめ用 (1) の、入力 y と誤差 t の関係の合計。w: 単語の重さ"""

    def __init__(self, d):
        self.d, self.v = d, 0.; z = lambda: torch.zeros((E, E), device=DEV); self.S, self.C, self.y, self.t, self.n = [z(), z()], [z(), z()], [0, 0], [0, 0], [0., 0.]

    def put(self, s, y, w, t, first=True):
        y = y * w; t = t * w; self.C[s].addmm_(y.T, t); self.t[s] = self.t[s] + (t * w).sum(0)
        if s:
            self.v += float(((t * self.d) ** 2).sum())
        if first:
            self.S[s].addmm_(y.T, y); self.y[s] = self.y[s] + (y * w).sum(0); self.n[s] += float((w ** 2).sum())


def fit(Z, d, seed):
    """合計 Z から、R個に縮めて広げる式を作って、4bit にする。d: 出力の場所ごとの大事さの平方根。返り値: cpu.<層>.pt に足すもの、ならし、確かめ用の文章で減った割合"""
    SG = re_.SG; S0, S1 = (Z.S[i] / Z.n[i] for i in (0, 1)); C0, C1 = (Z.C[i] / Z.n[i] for i in (0, 1)); my, mt = ([v[i] / Z.n[i] for i in (0, 1)] for v in (Z.y, Z.t)); Z.S = Z.C = None; free(); Sc = S0 - torch.outer(my[0], my[0]); C0 = C0 - torch.outer(my[0], mt[0])
    # 確かめ用のほうも、手がかりの平均を引いた形にそろえる
    S1 = S1 - torch.outer(my[0], my[1]) - torch.outer(my[1], my[0]) + torch.outer(my[0], my[0]); C1 = C1 - torch.outer(my[0], mt[1]) - torch.outer(my[1], mt[0]) + torch.outer(my[0], mt[0])
    mean = Sc.diagonal().mean(); best = None; g_ = torch.Generator(device=DEV).manual_seed(seed)
    for al in RIDGE:
        L = torch.linalg.cholesky(Sc + al * mean * torch.eye(E, device=DEV)); U = torch.linalg.solve_triangular(L, C0, upper=False) * d; Q = torch.linalg.qr(torch.randn(E, R + 128, device=DEV, generator=g_))[0]
        for _ in range(3):
            Q = torch.linalg.qr(U.T @ (U @ Q))[0]
        W = U @ Q; _, v = torch.linalg.eigh(W.T @ W); v = v.flip(1)[:, :R]; P = torch.linalg.solve_triangular(L.T, W @ v, upper=True).T; V = (Q @ v).T; r = float(((P @ S1) * P).sum() - 2 * ((P @ C1 * d) * V).sum())
        if best is None or r < best[0]:
            best = r, al, P, V / d
        del L, U, Q, W, v; free()
    r, al, P, M = best; del S1, C1, C0, Sc; free()
    qp, sp = q4(P, S0); Pq = qp.float() * sp[:, None]; A_ = Pq @ S0 @ Pq.T; M = had(M * SG[E], 1); sm = (M ** 2).mean(1).sqrt().clamp_min(1e-20); qm, om = q4((M / sm[:, None]).T.contiguous(), A_ * sm[:, None] * sm); Mq = qm.float() * om[:, None] * sm; b = had((mt[0] * SG[E])[None], 1)[0] - (my[0] @ Pq.T) @ Mq.T
    return dict(qp=qp.cpu(), sp=sp.cpu(), qm=qm.cpu(), sm=sm.cpu(), om=om.cpu(), bm=b.cpu(), bs=float(((Mq @ A_) * Mq).sum(1).mean().sqrt())), al, r * Z.n[1] / max(Z.v, 1e-30)


def main():
    begin(); from glimmer_calib import mix
    z = np.load(DATA); keep, tiny = z["keep"], int(env("V2_TEST", "0")) > 0; T8 = Gguf(Q8); A = open_(BASE, T8); SG = re_.SG; t0 = time.time(); DIR.mkdir(exist_ok=True)
    split = sorted(int(f.name.split(".")[1]) for f in A.dir.glob("cpu.*.pt")); L0 = split[0]
    for f in A.dir.iterdir():
        if not f.name.startswith("cpu.") and f.suffix != ".part" and f.name not in ("state.pt", "best.pt") and not (DIR / f.name).exists():
            try:
                os.link(f, DIR / f.name)
            except OSError:
                shutil.copyfile(f, DIR / f.name)
    if tiny:
        parts = mix(4000, 2, True)
    else:
        a, b = mix(USED, 1)[0], mix(USED + TOK, 1)[0]; old = {r.tobytes() for r in a.ids}; i = np.array([k for k, r in enumerate(b.ids) if r.tobytes() not in old]); i = np.random.default_rng(11).permutation(i); h = max(8, len(i) // 10)
        parts = [Docs({"x_ids": b.ids[q], "x_p": b.p[q], "x_n": b.n[q], "x_ja": b.ja[q]}, "x") for q in (i[h:], i[:h])]
    val, ev = Docs(z, "val", pick=np.array([0, 9]) if tiny else None), Docs(z, "ev", pick=np.array([0, 20]) if tiny else None); Ds = [*parts, val, ev]
    say(f"「あと足し」を作ります: {BASE} → {NAME} ({L0}〜{split[-1]}層、{R}個)。手がかり {len(Ds[0].n)}本 {int(Ds[0].n.sum())}語、選ぶ用 {len(Ds[1].n)}本 {int(Ds[1].n.sum())}語")
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep)); uni = np.unique(np.concatenate([d.ids.ravel() for d in Ds])); small = A.t["token_embd.weight"][0][1] == len(keep)
    tab = table([(T8, i) for i in uni], uni); XO = [d.embed(tab) for d in Ds[2:]]; tab = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni); XB = [d.embed(tab) for d in Ds]; del tab; XC = [[x.clone() for x in X] for X in XB[2:]]; free()  # XO: 元のモデル、XC: 直す前のモデル (どちらも確かめ用の文章だけ)
    fs = Sparse(SPARSE, OUT / f"est-{FRONT}.pt") if FRONT else None; nm = lambda l, x: f"blk.{l}.{x}.weight"; G8, GA = [norms(T8, l) for l in range(LAYERS)], [norms(A, l) for l in range(LAYERS)]
    gf = next((p for p in (OUT / "grad-g1.pt", Path(r"D:\MuseWorkspace\glimmer-old\to-hdd-0101\v2") / "grad-g1.pt") if p.exists()), None); GR = torch.load(gf, map_location="cpu")["row"] if gf else {}
    ex = ThreadPoolExecutor(1); read = lambda l: {x: T8.raw(nm(l, x)) for x in AT + FF}; nxt = ex.submit(read, 0); J = {}; f32 = lambda x: x.to(DEV).float(); YS = [[None] * len(X) for X in XB]; WS = [[None] * len(X) for X in XB[:2]]
    cells = lambda sets=range(4): ((s, k) for s in sets for k in range(len(XB[s])))
    wt = lambda x: torch.rsqrt((x ** 2).mean(-1, keepdim=True) + 1e-5)  # 単語の重さ: その場所の数の大きさで割る (この先の計算は、大きさをそろえてから読むため)

    def gap(B):  # 確かめ用の文章 (val と ev) の、元のモデルとのずれの大きさ (もとの数に対する %)
        e = s = 0.
        for j, X in enumerate(B):
            for k in range(len(X)):
                o = f32(XO[j][k]); u = Ds[2 + j].use(k, 0) & (torch.arange(o.shape[1], device=DEV)[None] > 0); w = wt(o); e += float((((f32(X[k]) - o) * w) ** 2).sum(-1)[u].sum()); s += float(((o * w) ** 2).sum(-1)[u].sum())
        return 100 * e / max(s, 1e-30)

    def give(l, c, Z):  # あと足しを作って、足して、記録する
        g0 = gap(XB[2:]); made = "qp" in c; al = got = 0
        if not made:
            q, al, got = fit(Z, Z.d, l); c.update(q); J[l]["減る割合"] = got
        w = side_w(c)
        for s, k in cells():
            XB[s][k] = (f32(XB[s][k]) + side(f32(YS[s][k]) * c["dy"], w)).to(BF).to("cpu")
        del w; free(); g1, g2 = gap(XB[2:]), gap(XC); J[l].update({"あと足しの前": g0, "あと": g1, "直さない場合": g2, "ならし": al}); save(c, DIR / f"cpu.{l}.pt"); put(ROOT / "loop" / f"side-{NAME}.json", json.dumps(J, ensure_ascii=False))
        say(f"  {l}層 元のモデルとのずれ {g0:.3f}% → {g1:.3f}% (ならし {'前に作ったもの' if made else al}、確かめ用の誤差 {100 * got:+.1f}%{J[l].get('down', '')})、直さない場合 {g2:.3f}%  ({(time.time() - t0) / 60:.1f}分、{vram()})")
    last = None
    for l in range(LAYERS):
        raw = nxt.result(); nxt = ex.submit(read, l + 1) if l + 1 < LAYERS else None; g8, g = G8[l], GA[l]; got = lambda x: decode(raw.pop(x), *T8.t[nm(l, x)][:2]).to(BF)
        # ---- 注意
        w8, w = {x: got(x) for x in AT}, {x: A.w(nm(l, x)).to(BF) for x in AT}
        for X in XO:
            for k in range(len(X)):
                X[k] = att(f32(X[k]), g8, w8).to(BF).to("cpu")
        for X in (*XB[2:], *XC):
            for k in range(len(X)):
                X[k] = att(f32(X[k]), g, w).to(BF).to("cpu")
        for s, k in cells(range(2)):
            x = f32(XB[s][k]); o = att(x, g, w); XB[s][k] = o.to(BF).to("cpu")
            if last is not None and last[2] is not None:
                u = Ds[s].use(k); last[2].put(s, f32(YS[s][k])[u] * last[1]["dy"], WS[s][k].to(DEV)[u], (att(x, g8, w8) - o)[u], False)
        del w, w8; free()
        if last is not None:  # 前の層の分を、ここで足す
            give(*last); last = None
        # ---- FFN
        w8 = {x: got(x) for x in FF}
        for X in XO:
            for k in range(len(X)):
                X[k] = ffn(f32(X[k]), g8, w8).to(BF).to("cpu")
        if l not in split:
            del w8; free(); w = {x: A.w(nm(l, x)).to(BF) for x in FF}; zs = fs.load(l) if fs and l in fs.l else None
            for D, X in (*zip(Ds, XB), *zip(Ds[2:], XC)):
                for k in range(len(X)):
                    X[k] = ffn(f32(X[k]), g, w, zs, D.ans(k)).to(BF).to("cpu")
            del w, zs; free(); print(f"  {l + 1}/{LAYERS}層 {time.time() - t0:.0f}秒", flush=True); continue
        J[l] = {}; f = DIR / f"cpu.{l}.pt"; made = f.exists(); c0 = torch.load(A.dir / f"cpu.{l}.pt", map_location="cpu"); c = torch.load(f, map_location="cpu") if made else dict(c0); pn, pn8 = g["post_ffw_norm"], g8["post_ffw_norm"]
        w = {x: re_.reopen(A.enc, A.dir / nm(l, x)) for x in FF}; cw = lambda c: {"g": (c["qg"].to(DEV).float() * c["sg"].to(DEV)[:, None]).to(BF), "u": (c["qu"].to(DEV).float() * c["su"].to(DEV)[:, None]).to(BF), "d": (c["qd"].to(DEV).float() * c["od"].to(DEV)[:, None] * c["sd"].to(DEV)).to(BF)}; cp, old = cw(c), cw(c0)
        y8 = lambda y: (had((y * SG[E]).reshape(-1, E), 1) / c["dy"]).round().clamp(-127, 127).view(y.shape)
        run = lambda y, r, cp: (lin(mid(y, w), w["ffn_down"]), F.silu(lin(r * c["dy"], cp["g"])) * lin(r * c["dy"], cp["u"]))  # GPU の分、CPU の部品の動き
        true = lambda x: rms(lin(mid(rms(x) * g8["ffn_norm"], w8), w8["ffn_down"]), 1e-8) * pn8  # 元の重みの答え
        if REFIT and not made:  # CPU が持つ部品の down を決め直す
            n = len(c["sel"]); H = [torch.zeros((n, n), device=DEV) for _ in range(2)]; B = [torch.zeros((n, E), device=DEV) for _ in range(2)]; m = [0., 0.]
            for s, k in cells(range(2)):
                if s == 0 and k % 2 and not tiny:
                    continue
                x = f32(XB[s][k])[Ds[s].use(k)]; y = rms(x) * g["ffn_norm"]; v, h = run(y, y8(y), cp); v = v + lin(h, cp["d"]); q = torch.rsqrt((v ** 2).mean(-1, keepdim=True) + 1e-8); w_ = wt(x); h = h * q * w_; t = (true(x) / pn - v * q) * w_; H[s].addmm_(h.T, h); B[s].addmm_(h.T, t); m[s] += float((w_ ** 2).sum())
            H, B = [a / b for a, b in zip(H, m)], [a / b for a, b in zip(B, m)]; sc = H[0].diagonal().clamp_min(1e-20).sqrt(); bst = (0., None, 0); I = torch.eye(n, device=DEV); wo = pn ** 2
            for al in (.003, .01, .03, .1, .3, 1.):
                D = torch.cholesky_solve(B[0] / sc[:, None], torch.linalg.cholesky(H[0] / sc[:, None] / sc + al * I)) / sc[:, None]; r = float((((H[1] @ D) * D - 2 * D * B[1]) * wo).sum())
                if r < bst[0]:
                    bst = r, D, al
            if bst[1] is not None:
                W = cp["d"].float() + bst[1].T; sd = (W ** 2).mean(0).sqrt().clamp_min(1e-20); q, od = q4(W / sd, H[0] * sd[:, None] * sd); a_ = (cp["d"].float() * pn[:, None]).norm(dim=0); c.update(qd=q.cpu(), sd=sd.cpu(), od=od.cpu()); cp = cw(c); c["nd"] = (c["nd"].to(DEV) * (cp["d"].float() * pn[:, None]).norm(dim=0) / a_.clamp_min(1e-20)).cpu()
            J[l]["down"] = f"、down の決め直し {bst[2]}"; del H, B, sc, I, bst; free()
        q = GR.get((min(l + 1, LAYERS - 1), "ffn_down")); d = torch.ones(E, device=DEV) if q is None else (q.to(DEV) / GA[min(l + 1, LAYERS - 1)]["post_ffw_norm"] ** 2); d = (d / d.median()).clamp(.05, 20).sqrt(); Z = None if "qp" in c else Sums(d); e0 = [0., 0.]
        for s, k in cells():
            x = f32(XB[s][k]); y = rms(x) * g["ffn_norm"]; r = y8(y); YS[s][k] = r.to(torch.int8).to("cpu"); v, h = run(y, r, cp); o = rms(v + lin(h, cp["d"]), 1e-8) * pn; XB[s][k] = (x + o).to(BF).to("cpu")
            if s < 2 and Z is not None:
                u = Ds[s].use(k); WS[s][k] = wt(x).cpu(); a_ = true(x[u]); t = a_ - o[u]; Z.put(s, r[u] * c["dy"], wt(x[u]), t)
                if s:
                    e0[0] += float((t ** 2).sum()); e0[1] += float((a_ ** 2).sum())
        J[l]["FFN の誤差"] = 100 * e0[0] / max(e0[1], 1e-30)
        for X in XC:
            for k in range(len(X)):
                x = f32(X[k]); y = rms(x) * g["ffn_norm"]; v, h = run(y, y8(y), old); X[k] = (x + rms(v + lin(h, old["d"]), 1e-8) * pn).to(BF).to("cpu")
        del w, w8, cp, old; free()
        if l >= NOW:
            give(l, c, Z)
        else:
            last = l, c, Z
    T = torch.load(OUT / "teacher.pt") if not tiny else {"val": XO[0], "ev": XO[1]}; O, on8, on = head(T8, keep), T8.w("output_norm.weight"), A.w("output_norm.weight"); res = {}
    for n_, (a, b) in {BASE: XC, NAME: XB[2:]}.items():
        rv, re = score(val, a, T["val"], on8, O, on, pos), score(ev, b, T["ev"], on8, O, on, pos); res[n_] = {"選ぶ用": rv.tolist(), "文章ごと": re.tolist(), "日本語か": ev.ja.tolist()}; say(f"{n_}  選ぶ用のずれ {rv[:, 0].mean():.4f}  採点用 {show(re, ev.ja)}")
    put(ROOT / "loop" / f"side-{NAME}-kl.json", json.dumps(res, ensure_ascii=False)); say(f"できました: {NAME} ({(time.time() - t0) / 60:.0f}分)")


if __name__ == "__main__":
    main()
