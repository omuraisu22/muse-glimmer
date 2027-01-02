#!/usr/bin/env python3
"""圧縮の手がかりの量と、ならし方をくらべる。元のモデルの流れの上で、決まった層の重みを圧縮し、手がかりに使っていない文章で、その部分の出力の誤差を測る。
手がかりは、今までの 123本 (約6万語) に、学習用の文章 (よそのお手本と、Glimmer 自身が書いたもの) を足していく。
TR_LAYERS=13,24,39: 調べる層。TR_TOKENS: 足す文章の単語の数。結果は loop/calib-result.json"""
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_eval import find, load
from glimmer_lab import had, rot_h
import glimmer_lab as lab
import glimmer_make as gm
import glimmer_remake as re_
from glimmer_ora import Ora, hadamard

LS = [int(x) for x in env("TR_LAYERS", "13,24,39").split(",")]
TOK, RES = int(env("TR_TOKENS", "220000")), ROOT / "loop" / "calib-result.json"


def mix(tok, parts, tiny=False, cut=768):
    """学習用の文章から、日本語と英語・コードを半分ずつ、全部で tok 語くらい選び、parts 個の組に分ける"""
    rows = []
    for f in ("glimmer-train2.npz", "glimmer-own.npz"):
        z = np.load(ROOT / "loop" / f); ids, p, n, ja = (z[f"tr_{x}"] for x in ("ids", "p", "n", "ja"))
        for i in range(len(n)):
            m = min(int(n[i]), cut); r = np.zeros(cut, np.int32); r[:m] = ids[i, :m]
            rows.append((r, min(int(p[i]), m - 1), m, bool(ja[i])))
    got, out = [{True: 0, False: 0} for _ in range(parts)], [[] for _ in range(parts)]
    for i in np.random.default_rng(3).permutation(len(rows)):
        r = rows[i]; k = min(range(parts), key=lambda q: got[q][r[3]])
        if got[k][r[3]] < tok / parts / 2 and (not tiny or len(out[k]) < 2):
            got[k][r[3]] += r[2]; out[k].append(r)
    mk = lambda o: {"x_ids": np.stack([r[0] for r in o]), "x_p": np.array([r[1] for r in o]), "x_n": np.array([r[2] for r in o]), "x_ja": np.array([r[3] for r in o])}
    return [Docs(mk(o), "x") for o in out]


def eig(H):  # 大きさをそろえてから分解する (そのままだと、GPU の分解が収束しないことがある)
    if not bool(torch.isfinite(H).all()):
        raise RuntimeError("入力の関係に nan があります")
    H = H / H.diagonal().mean(); H.diagonal().add_(1e-6)
    try:
        return torch.linalg.eigh(H)
    except Exception as e:
        say(f"  GPU で分解できなかったので、CPU でやり直します: {str(e)[:60]}"); a, V = torch.linalg.eigh(H.double().cpu()); return a.float().to(DEV), V.float().to(DEV)


def main():
    begin()
    lab.HAD = hadamard(DEV); re_.signs(); SG = re_.SG; SG[NF] = (torch.randint(0, 2, (NF,), generator=torch.Generator().manual_seed(9)).float() * 2 - 1).to(DEV); enc = re_.Enc(); t0 = time.time(); tiny = int(env("V2_TEST", "0")) > 0
    T8, V = Gguf(Q8), Gguf(find("V141") or OLD)
    O19 = None if tiny else Ora(Path(r"D:\MuseWorkspace\ora19"), T8, DEV, decode)
    z = np.load(DATA)
    ev, sets = Docs(z, "ev", pick=np.array([0, 20]) if tiny else None), [Docs(z, "cal", pick=np.arange(2) if tiny else None), *mix(TOK, 1, tiny)]
    say(f"手がかりの量のくらべ: " + " + ".join(f"{len(d.n)}本 {int(d.n.sum())}語 (日本語 {int(d.n[d.ja].sum())})" for d in sets))
    uni = np.unique(np.concatenate([d.ids.ravel() for d in (ev, *sets)])); eq = table([(T8, i) for i in uni], uni)
    XE, XS = ev.embed(eq), [d.embed(eq) for d in sets]; del eq; free()
    ex = ThreadPoolExecutor(1); read = lambda l: {x: T8.raw(f"blk.{l}.{x}.weight") for x in AT + FF}
    G8 = [norms(T8, l) for l in range(max(LS) + 1)]  # 先読みの係と同じファイルを同時に読むと壊れるので、先に全部読んでおく
    nxt = ex.submit(read, 0); J = {}
    ok = [ev.ans(k) & ev.use(k, 0) for k in range(len(ev.b))]
    for l in range(max(LS) + 1):
        raw = nxt.result(); nxt = ex.submit(read, min(l + 1, LAYERS - 1)); g = G8[l]
        if not bool(torch.isfinite(XE[0]).all()):
            raise RuntimeError(f"{l}層の入力が nan です")
        nm = lambda x: f"blk.{l}.{x}.weight"; dec = lambda x: decode(raw[x], *T8.t[nm(x)][:2])

        def err(fn, w0, w1):  # 出力 (足し込む分) の、元とのずれの割合。日本語、英語・コード
            a = np.zeros((2, 2))
            for k, (idx, L) in enumerate(ev.b):
                x = XE[k].to(DEV).float(); r0 = fn(x, g, w0) - x; r1 = fn(x, g, w1) - x
                e, s = (((r1 - r0) ** 2).sum(-1) * ok[k]).sum(1), ((r0 ** 2).sum(-1) * ok[k]).sum(1)
                for j, i in enumerate(idx):
                    a[int(ev.ja[i])] += [float(e[j]), float(s[j])]
            return a[1, 0] / a[1, 1], a[0, 0] / a[0, 1]

        def note(part, how, r):
            J.setdefault(f"{l}層 {part}", {})[how] = r; say(f"  {l}層 {part} {how}: 日本語 {r[0]:.4f}  英語・コード {r[1]:.4f}  ({time.time() - t0:.0f}秒)")
            put(RES, json.dumps(J, ensure_ascii=False, indent=1))

        def comp(x, fc, r, rot, H=None, sweep=None):
            C = T8.t[nm(x)][0][0]; q = dec(x).float(); q = had(q * SG[C], 1) if rot else q
            _, o = enc.encode(q, fc, re_.ST[r], H=H, sweep=sweep); return ((had(o, 1) * SG[C]) if rot else o).to(BF)

        def others(part, xs, fn, w):  # V141 と Ora の同じ部分
            for n_, A in (("V141", V), ("Ora", O19)):
                if A is not None:
                    note(part, n_, err(fn, w, {**w, **{x: load(A, nm(x)).to(BF) for x in xs}})); free()

        def moment(H, n, D, S, get):
            for k in range(len(S)):
                for y in get(S[k], D.use(k)):
                    H.addmm_(y.T, y); n += len(y)
            return n
        # ---- 注意
        w = {x: dec(x).to(BF) for x in AT}
        if l in LS:
            others("注意", AT, att, w)
            H1, H2, n = torch.zeros((E, E), device=DEV), torch.zeros((4096, 4096), device=DEV), 0
            for s, (D, S) in enumerate(zip(sets, XS)):
                f = lambda x: rms(x.to(DEV)) * g["attn_norm"]
                n = moment(H1, n, D, S, lambda x, u: [f(x)[u]]); moment(H2, 0, D, S, lambda x, u: [heads(f(x), g, w)[u]])
                e1, e2 = eig(H1), eig(H2)
                for ga in (.5, .75, 1.):
                    new = {}
                    for (ev_, V_), xs, C in ((e1, (("attn_q", 2.0625), ("attn_gate", 2.0625)), E), (e2, (("attn_output", 3.125),), 4096)):
                        h = (V_ * (ev_ / ev_.mean()).clamp_min(1e-6) ** ga) @ V_.T; h = gm.ridge(h, .02, .02); rot_h(h, SG[C]); h = [h.flip(0, 1).contiguous()]; fc = gm.Fac(h)
                        for x, r in xs:
                            new[x] = comp(x, fc, r, True)
                        del fc; free()
                    note("注意 q・gate 2.06 o 3.125", f"{n}語 偏り{ga}", err(att, w, {**w, **new})); del new; free()
                del e1, e2; free()
            del H1, H2; free()
        for D, S in ((ev, XE), *zip(sets, XS)):
            for k in range(len(S)):
                S[k] = att(S[k].to(DEV).float(), g, w).to(BF).to("cpu")
        del w; free()
        # ---- FFN
        w = {x: dec(x).to(BF) for x in FF}
        if l in LS:
            f = lambda x, u: (rms(x.to(DEV)) * g["ffn_norm"])[u]
            others("gate・up", ("ffn_gate", "ffn_up"), ffn, w); others("down", ("ffn_down",), ffn, w)
            # 部品ごとの大事さ (この部分の出力の誤差に、どれだけ効くか)
            nd = (w["ffn_down"].float() ** 2).sum(0); q_ = {x: [torch.zeros(NF, device=DEV), torch.zeros(NF, device=DEV)] for x in FF}; cnt = 0
            for D, S in zip(sets, XS):
                for k in range(len(S)):
                    for y in f(S[k], D.use(k)).split(2048):
                        g_, u_ = lin(y, w["ffn_gate"]), lin(y, w["ffn_up"]); sg = torch.sigmoid(g_); si = g_ * sg; m_ = si * u_
                        om = 1 / (lin(m_, w["ffn_down"]) ** 2).sum(-1, keepdim=True); cnt += len(y)
                        q_["ffn_gate"][0] += (om * ((sg + g_ * sg * (1 - sg)) * u_) ** 2).sum(0); q_["ffn_gate"][1] += (g_ ** 2).sum(0)
                        q_["ffn_up"][0] += (om * si ** 2).sum(0); q_["ffn_up"][1] += (u_ ** 2).sum(0); q_["ffn_down"][0] += (om * m_ ** 2).sum(0)
            del g_, u_, sg, si, m_, om; free()
            WT = {x: (nd * q_[x][0]).clamp_min(1e-30) for x in ("ffn_gate", "ffn_up")}  # 行の重さ
            imp = {"ffn_gate": WT["ffn_gate"] * q_["ffn_gate"][1], "ffn_up": WT["ffn_up"] * q_["ffn_up"][1], "ffn_down": nd * q_["ffn_down"][0]}
            order = sum(v / v.sum() for v in imp.values()).argsort(); back = order.argsort()  # 大事でない順
            say(f"  {l}層 大事な 24×256個の割合: " + " ".join(f"{x[4:]} {float(v[order[-6144:]].sum() / v.sum()):.3f}" for x, v in imp.items()))
            H, n = torch.zeros((E, E), device=DEV), 0
            for s, (D, S) in enumerate(zip(sets, XS)):
                n = moment(H, n, D, S, lambda x, u: [f(x, u)]); ev_, V_ = eig(H)
                for ga, ro in ((.5, 0), (.75, 0), (1., 0), *(((1., 1),) if s else ())):
                    h = gm.ridge((V_ * (ev_ / ev_.mean()).clamp_min(1e-6) ** ga) @ V_.T, .02, .02)
                    if ro:
                        rot_h(h, SG[E])
                    h = [h.flip(0, 1).contiguous()]; fc = gm.Fac(h)
                    new = {x: comp(x, fc, 2.0625, bool(ro)) for x in ("ffn_gate", "ffn_up")}; del fc
                    note("gate・up", f"{n}語 偏り{ga}{' 回転' if ro else ''}", err(ffn, w, {**w, **new})); del new; free()
            for ga in (.5, 1.):  # 行の重さ、並べかえ＋2段の bit (全部 1.56bit、大事な 24組だけ2枚目を重ねる。平均 2.04bit)
                h = [gm.ridge((V_ * (ev_ / ev_.mean()).clamp_min(1e-6) ** ga) @ V_.T, .02, .02).flip(0, 1).contiguous()]; fc = gm.Fac(h)
                new = {x: enc.encode(dec(x).float(), fc, (2,), wt=WT[x])[1].to(BF) for x in ("ffn_gate", "ffn_up")}
                note("gate・up", f"{n}語 偏り{ga} 行の重さ", err(ffn, w, {**w, **new})); new = {}
                for x in ("ffn_gate", "ffn_up"):
                    q, t = dec(x).float()[order], WT[x][order]; c = NF - 24 * 256
                    new[x] = torch.cat((enc.encode(q[:c].contiguous(), fc, (1.5,), wt=t[:c].contiguous())[1], enc.encode(q[c:].contiguous(), fc, (1.5, 1.5), wt=t[c:].contiguous())[1]))[back].to(BF); del q; free()
                note("gate・up", f"{n}語 偏り{ga} 行の重さ 2段のbit", err(ffn, w, {**w, **new})); del new, fc; free()
            del ev_, V_
            del H; free(); HC, n = None, 0
            for s, (D, S) in enumerate(zip(sets, XS)):
                H = torch.zeros((NF, NF), device=DEV) if HC is None else HC.to(DEV)
                n = moment(H, n, D, S, lambda x, u: [mid(y, w).flip(1) for y in f(x, u).split(4096)]); HC = H.cpu(); del H; free()
                for r, a, lam, ro, sw in ((2.0625, .1, .2, 0, 0), (2.0625, .1, .2, 0, 1), (2.0625, .03, .06, 0, 1), (2.0625, .01, .025, 0, 1), *(((2.0625, .03, .06, 1, 1),) if s else ()), (3.125, .03, .06, 0, 0), (3.125, .03, .06, 0, 1)):
                    h = gm.ridge(HC.to(DEV), a, lam)
                    if ro:  # 逆順をいったん戻してから回転する
                        h = h.flip(0, 1).contiguous(); free(); rot_h(h, SG[NF]); h = h.flip(0, 1).contiguous(); free()
                    hc = h.cpu() if sw else None; h = [h]; fc = gm.Fac(h); q = comp("ffn_down", fc, r, bool(ro), hc, sw); del fc, hc; free()
                    note(f"down {r}", f"{n}語 ならし{a}・{lam}{' 回転' if ro else ''} 見直し{sw}", err(ffn, w, {**w, "ffn_down": q})); del q; free()
            for a, lam in ((.1, .2), (.03, .06)):  # down: 大事な部品をうしろに並べて、うしろの 24組だけ2枚目を重ねる。H は逆順なので、大事な順に並べればよい
                o_ = (NF - 1 - order.flip(0))  # 逆順の H の中での場所
                h = gm.ridge(HC.to(DEV), a, lam); h = h[o_]; free(); h = h[:, o_].contiguous(); free(); hc = h.cpu(); h = [h]; fc = gm.Fac(h)
                q = enc.encode(dec("ffn_down").float()[:, order].contiguous(), fc, (1.5, 1.5), top=24, H=hc, sweep=1)[1][:, back].to(BF); del fc, hc; free()
                note("down 2.0625", f"{n}語 ならし{a}・{lam} 見直し1 2段のbit", err(ffn, w, {**w, "ffn_down": q})); del q; free()
            del HC
        if l < max(LS):
            for D, S in ((ev, XE), *zip(sets, XS)):
                for k in range(len(S)):
                    S[k] = ffn(S[k].to(DEV).float(), g, w).to(BF).to("cpu")
        del w, raw; free()
        if l % 6 == 5:
            say(f"  {l + 1}層まで {time.time() - t0:.0f}秒 {vram()}")
    say(f"手がかりの量のくらべ 終わり ({(time.time() - t0) / 60:.0f}分)")


if __name__ == "__main__":
    main()
