#!/usr/bin/env python3
"""調べもの: 圧縮のとき、前の列の誤差を後ろの列で打ち消す計算が、正しく効いているか。
loop/dump/ の見本 (34層の FFN の入力と、元の重み) で、gate の 256行を圧縮し直して、誤差をくらべる。作業場 (CPU) では 0.0228 (V170 の重みは 0.178)"""
from glimmer_core import *
import glimmer_lab as lab, glimmer_remake as rmk, glimmer_make as gm
from glimmer_ora import hadamard


def stream():
    """V170 を TR_L 層まで動かして、手がかりの文章と、答え合わせの文章で、FFN の入力の様子がどれだけちがうかを見る"""
    from glimmer_calib import mix
    from glimmer_attr import open_
    from glimmer_eval import load
    begin(); lab.HAD = hadamard(DEV); rmk.signs(); l, enc, SG, B = int(env("TR_L", "34")), rmk.Enc(), rmk.SG[E], env("TR_BASE", "V170"); z = np.load(DATA); keep = z["keep"]; T8 = Gguf(Q8); A = open_(B, T8)
    D = {"cal": Docs(z, "cal"), "mix": mix(int(env("TR_TOKENS", "60000")), 1)[0], "val": Docs(z, "val"), "ev": Docs(z, "ev")}; pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep)); uni = np.unique(np.concatenate([d.ids.ravel() for d in D.values()])); small = A.t["token_embd.weight"][0][1] == len(keep)
    tab = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni); X = {k: d.embed(tab) for k, d in D.items()}; del tab; free(); nm, t0 = (lambda l, x: f"blk.{l}.{x}.weight"), time.time()
    for i in range(l + 1):
        g, w = norms(A, i), {x: load(A, nm(i, x)) for x in AT}
        for v in X.values():
            for k in range(len(v)):
                v[k] = att(v[k].to(DEV).float(), g, w).to(BF).to("cpu")
        del w; free()
        if i == l:
            break
        w = {x: load(A, nm(i, x)).to(BF) for x in FF}
        for v in X.values():
            for k in range(len(v)):
                v[k] = ffn(v[k].to(DEV).float(), g, w).to(BF).to("cpu")
        del w; free()
    say(f"{B} の {l}層まで {time.time() - t0:.0f}秒"); yf = lambda x: rms(x) * g["ffn_norm"]; gr = next(p for p in (OUT / "grad-g1.pt", Path(r"D:\MuseWorkspace\glimmer-old\to-hdd-0101\v2") / "grad-g1.pt") if p.exists()); GR = torch.load(gr, map_location="cpu")
    def ys(n, ans=False, ja=None):
        for k in range(len(X[n])):
            m = D[n].use(k, 0) & D[n].ans(k) if ans else D[n].use(k)
            if ja is not None:
                m = m & torch.from_numpy(D[n].ja[D[n].b[k][0]] == ja).to(DEV)[:, None]
            yield k, yf(X[n][k].to(DEV))[m]
    def mom(n, tok=False, **k_):
        H, c, mu = torch.zeros((E, E), device=DEV), 0., torch.zeros(E, device=DEV)
        for k, y in ys(n, **k_):
            c += len(y); mu += y.sum(0)
            if tok:
                i_, L_ = D[n].b[k]; a = torch.stack([GR["tok"][l, x][torch.from_numpy(i_), :L_].to(DEV)[D[n].use(k)].clamp_min(1e-20).log() for x in ("ffn_gate", "ffn_up")]).mean(0); y = y * (torch.exp(a * .25)[:, None] / GR["mid"][l, "ffn_gate"] ** .25)
            H.addmm_(y.T, y)
        return H, c, mu
    S = {"cal": mom("cal"), "cal重み": mom("cal", True), "mix": mom("mix"), "val答え": mom("val", ans=True), "ev日本語": mom("ev", ans=True, ja=True), "ev英語": mom("ev", ans=True, ja=False)}; T = {k: S[k] for k in ("cal", "mix", "val答え", "ev日本語", "ev英語")}; m0 = T["val答え"][2] / T["val答え"][1]
    for k, (H, c, mu) in S.items():
        m = mu / c; say(f"  {k}: {int(c)}語 大きさ {float(H.diagonal().sum() / c / E):.3f}、平均の向きの割合 {float((m ** 2).sum() / (H.diagonal().sum() / c)):.3f}、val の平均との角度 cos {float((m @ m0) / m.norm() / m0.norm()):.4f}、大きい列 {[(int(i), round(float(m[i]), 1)) for i in m.abs().topk(5)[1]]}")
    for x in ("ffn_gate", "ffn_up"):
        w8 = T8.w(nm(l, x))[:256].float()

        def show(t, q):
            d = q - w8; o = []
            for k, (H, c, mu) in T.items():
                m = mu / c; C = H / c; av = ((w8 @ C) * w8).sum(1) - (w8 @ m) ** 2; o.append(f"{k} {float(((d @ C) * d).sum() / av.sum()):.4f} (定数を引くと {float((((d @ C) * d).sum(1) - (d @ m) ** 2).sum() / av.sum()):.4f})")
            say(f"  {x} {t:<20} " + "  ".join(o))
        show(B, load(A, nm(l, x))[:256].float()); wt = GR["row"][l, x].to(DEV).clamp_min(1e-30)[:256]

        def make(Hs, wt=None):
            H_ = sum(S[k][0] for k in Hs) / sum(S[k][1] for k in Hs); h = gm.power(H_, 1.).flip(0, 1).contiguous(); lab.rot_h(h, SG); h = h.flip(0, 1).contiguous(); fc = gm.Fac([h]); del h, H_; p, q = enc.encode(lab.had(w8 * SG, 1), fc, (2,), wt=wt, sweep=0); return lab.had(q, 1) * SG
        for n, H_ in (("cal", ["cal"]), ("cal重み", ["cal重み"]), ("mix", ["mix"]), ("cal+mix", ["cal", "mix"]), ("cal重み+mix", ["cal重み", "mix"]), ("val答え(ずる)", ["val答え"])):
            show(n, make(H_))
        show("cal+mix 行の重さ", make(["cal", "mix"], wt))


def main():
    if env("TR_STAGE", "") == "stream":
        return stream()
    begin(); lab.HAD = hadamard(DEV); rmk.signs(); l, dp, enc, SG = int(env("TR_L", "34")), ROOT / "loop" / "dump", rmk.Enc(), rmk.SG[E]
    y = torch.load(dp / f"y-{l}.pt", map_location="cpu")["y"].to(DEV).float(); n = len(y); T, V = slice(0, n - 1024), slice(n - 1024, n); R = torch.arange(0, 256, device=DEV)
    yr = lab.had(y * SG, 1); mr = yr[T].mean(0); H = y[T].T @ y[T] / (n - 1024)
    for x in ("ffn_gate", "ffn_up"):
        w8 = decode(np.fromfile(dp / f"q8-{l}-{x}.bin", np.uint8), [E, NF], 8)[:256].float()

        def show(t, q):
            d = q - w8; e = y @ d.T; a = y @ w8.T; av = ((a[V] - a[V].mean(0)) ** 2).sum(); b = (lab.had(d * SG, 1) * mr).view(256, 26, 256).sum(2)
            say(f"  {x} {t:<34} 誤差/答えのゆれ {float((e[V] ** 2).sum() / av):.4f}  定数を引くと {float(((e[V] - e[T].mean(0)) ** 2).sum() / av):.4f}  重み {float((d ** 2).sum() / (w8 ** 2).sum()):.4f}  平均の向き {[round(float(v) * 1e4, 1) for v in (b.cumsum(1) ** 2).mean(0)][::5]}")
        f = OUT / "V170" / f"blk.{l}.{x}.weight"; show("V170", rmk.reopen(enc, f)[:256].float())

        def make(H_, sweep=0, wt=None, rs=(2,)):
            h = gm.power(H_.clone(), 1.).flip(0, 1).contiguous(); lab.rot_h(h, SG); h = h.flip(0, 1).contiguous(); fc = gm.Fac([h]); p, q = enc.encode(lab.had(w8 * SG, 1), fc, rs, wt=wt, sweep=sweep); return lab.had(q, 1) * SG
        show("作り直し 見直しなし", make(H)); show("作り直し 見直し1回", make(H, 1)); show("作り直し 1.5bit", make(H, 0, rs=(1.5,))); show("作り直し 3bit", make(H, 0, rs=(1.5, 1.5)))
        gr = next((p for p in (OUT / "grad-g1.pt", Path(r"D:\MuseWorkspace\glimmer-old\to-hdd-0101\v2") / "grad-g1.pt") if p.exists()), None)
        if gr:
            G_ = torch.load(gr, map_location="cpu"); wt = G_["row"][l, x].to(DEV).clamp_min(1e-30)[:256]; say(f"  行の重さ: 中央を 1 として、最小 {float(wt.min() / wt.median()):.3g} 最大 {float(wt.max() / wt.median()):.3g}"); show("作り直し 行の重さつき", make(H, 0, wt)); show("作り直し 行の重さつき 見直し1回", make(H, 1, wt))
            if (l, x) in G_["tok"]:
                t_ = G_["tok"][l, x].float(); m_ = float(G_["mid"][l, x]); t_ = t_[t_ > 0]; say(f"  単語の重さ: 中央 {m_:.3g}、中央の何倍か 99% {float(t_.view(-1)[::7].sort()[0][int(len(t_.view(-1)[::7]) * .99)]) / m_:.3g} 最大 {float(t_.max()) / m_:.3g}、平均 {float(t_.mean()) / m_:.3g}")


if __name__ == "__main__":
    main()
