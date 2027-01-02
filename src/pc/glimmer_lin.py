#!/usr/bin/env python3
"""FFN の圧縮で残った誤差のうち、入力からの直線の式 (縮める数 R の、P と M の2枚) で取り戻せる分を調べる。
取り戻せるなら、CPU が手のあいているとき (GPU が次の層の注意を計算しているあいだ) に計算して、清書のように次の層の注意のあとで足せる。
TR_BASE の流れの上で、TR_LAYERS の層について。式は学習用の文章 (圧縮の手がかりとは別のもの) で決めて、選ぶ用・採点用の文章で確かめる。結果は loop/lin-result.json"""
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_attr import open_
from glimmer_eval import load

BASE, LS, BB = env("TR_BASE", "V200"), [int(x) for x in env("TR_LAYERS", "12,16,20,24,28,32,36,40,44,48,51").split(",")], 2048
RANKS, RIDGE = (128, 256, 512, 1024), (.01, .03, .1, .3)


def fresh(mix, n, used, tiny):
    """圧縮の手がかりに使った文章 (mix(used, 1)) を除いた、別の文章を n語くらい"""
    if tiny:
        return mix(n, 1, True)[0]
    a, b = mix(used, 1)[0], mix(used + n, 1)[0]; old = {r.tobytes() for r in a.ids}; i = np.array([k for k, r in enumerate(b.ids) if r.tobytes() not in old]); return Docs({"x_ids": b.ids[i], "x_p": b.p[i], "x_n": b.n[i], "x_ja": b.ja[i]}, "x")


def main():
    begin(); from glimmer_calib import mix
    z = np.load(DATA); keep, tiny = z["keep"], int(env("V2_TEST", "0")) > 0; T8 = Gguf(Q8); A = open_(BASE, T8); val = [Docs(z, "val", pick=np.array([0, 9]) if tiny else None), Docs(z, "ev", pick=np.array([0, 20]) if tiny else None)]; tr = [fresh(mix, int(env("TR_TOKENS", "90000")), int(env("TR_USED", "240000")), tiny)]
    Ds = [*tr, *val]; nt = len(tr); pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep)); uni = np.unique(np.concatenate([d.ids.ravel() for d in Ds])); small = A.t["token_embd.weight"][0][1] == len(keep)
    tab = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni); XS = [d.embed(tab) for d in Ds]; del tab; free(); nm = lambda l, x: f"blk.{l}.{x}.weight"; ex = ThreadPoolExecutor(1); read = lambda l: {x: T8.raw(nm(l, x)) for x in FF}; nxt = ex.submit(read, LS[0]); J, t0 = {}, time.time()
    say(f"{BASE} の FFN の誤差を、入力からの直線の式で取り戻せるか調べます (手がかり {sum(int(d.n.sum()) for d in tr)}語)")
    for l in range(max(LS) + 1):
        g, w = norms(A, l), {x: load(A, nm(l, x)).to(BF) for x in AT}; XS = [[att(x.to(DEV).float(), g, w).to(BF).to("cpu") for x in X] for X in XS]; w = {x: load(A, nm(l, x)).to(BF) for x in FF}; free()
        if l in LS:
            raw = nxt.result(); i = LS.index(l); nxt = ex.submit(read, LS[i + 1]) if i + 1 < len(LS) else None; w8 = {x: decode(raw.pop(x), *T8.t[nm(l, x)][:2]).to(BF) for x in FF}; pn = g["post_ffw_norm"]; f = lambda y, v: rms(lin(mid(y, v), v["ffn_down"]), 1e-8) * pn

            def Y(ks, lo):
                for k_ in ks:
                    for k, x in enumerate(XS[k_]):
                        yield from (rms(x.to(DEV).float()) * g["ffn_norm"])[Ds[k_].use(k, lo)].split(BB)
            S, C, my, mr, n = torch.zeros((E, E), device=DEV), torch.zeros((E, E), device=DEV), 0, 0, 0
            for y in Y(range(nt), 20):
                r = f(y, w8) - f(y, w); S.addmm_(y.T, y); C.addmm_(y.T, r); my = my + y.sum(0); mr = mr + r.sum(0); n += len(y)
            my, mr = my / n, mr / n; S = S / n - torch.outer(my, my); C = C / n - torch.outer(my, mr); d = S.diagonal().mean(); V = [(y, f(y, w8)) for y in Y(range(nt, len(Ds)), 0)]; V = [(y, a, a - f(y, w)) for y, a in V]; den = sum(float((a ** 2).sum()) for _, a, _ in V); o = {"今": 100 * sum(float((r ** 2).sum()) for *_, r in V) / den, "平均だけ": 100 * sum(float(((r - mr) ** 2).sum()) for *_, r in V) / den}
            for al in RIDGE:
                L = torch.linalg.cholesky(S + al * d * torch.eye(E, device=DEV)); U = torch.linalg.solve_triangular(L, C, upper=False); Q = torch.linalg.qr(torch.randn(E, max(RANKS) + 96, device=DEV))[0]
                for _ in range(3):
                    Q = torch.linalg.qr(U.T @ (U @ Q))[0]
                W = U @ Q; ev, vv = torch.linalg.eigh(W.T @ W); vv = vv.flip(1)
                for R in (*RANKS, E):
                    B, Vt = (torch.linalg.solve_triangular(L.T, U, upper=True), None) if R == E else (torch.linalg.solve_triangular(L.T, W @ vv[:, :R], upper=True), (Q @ vv[:, :R]).T); e = 0.
                    for y, _, r in V:
                        p = (y - my) @ B; e += float(((r - mr - (p if Vt is None else p @ Vt)) ** 2).sum())
                    k = "全部" if R == E else str(R); e = 100 * e / den; o[k] = min(o.get(k, [9e9, 0]), [e, al])
                del L, U, Q, W, B, Vt; free()
            J[l] = o; say(f"  {l}層 誤差 {o['今']:.2f}% → 平均だけ {o['平均だけ']:.2f}% " + " ".join(f"R{k} {o[k][0]:.2f}%" for k in (*map(str, RANKS), "全部")) + f" (ならし {o['512'][1]})  ({time.time() - t0:.0f}秒、{vram()})"); put(ROOT / "loop" / "lin-result.json", json.dumps({BASE: J}, ensure_ascii=False)); del w8, S, C, V; free()
        XS = [[ffn(x.to(DEV).float(), g, w).to(BF).to("cpu") for x in X] for X in XS]; del w; free()
    say("おわり")


if __name__ == "__main__":
    main()
