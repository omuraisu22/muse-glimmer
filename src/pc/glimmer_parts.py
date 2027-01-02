#!/usr/bin/env python3
"""FFN の部品 (19,968個) ごとに、答えへの効き方と、GPU の圧縮による誤差を測る。「分け合い」(大事な部品を CPU が 4bit で持ち、GPU は残りだけを持って 1個あたりの bit を増やす) の検討。
TR_BASE の流れの上で、TR_L0 層から後ろの全部の層について、部品ごとに、その語の FFN の出力の大きさに対する割合で:
 大きさ (h² × 出口の長さ²)、gate・up の誤差、down の誤差、はっきり効いている語の割合 (出力の 1e-6、1e-5、1e-4 より大きい)
結果: loop/parts-<TR_BASE>.npz (作業場で、分け方を決めるのに使う)"""
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_attr import open_
from glimmer_eval import load

BASE, L0, BB = env("TR_BASE", "V170"), int(env("TR_L0", "11")), 1024
TH = (1e-6, 1e-5, 1e-4)


def main():
    begin(); z = np.load(DATA); keep, tiny = z["keep"], int(env("V2_TEST", "0")) > 0; T8 = Gguf(Q8); A = open_(BASE, T8)
    Ds = [Docs(z, "val", pick=np.array([0, 9]) if tiny else None), Docs(z, "cal", pick=np.arange(2) if tiny else np.arange(0, 123, 3))]
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep)); uni = np.unique(np.concatenate([d.ids.ravel() for d in Ds])); small = A.t["token_embd.weight"][0][1] == len(keep)
    tab = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni); XS = [d.embed(tab) for d in Ds]; del tab; free()
    nm = lambda l, x: f"blk.{l}.{x}.weight"; ex = ThreadPoolExecutor(1); read = lambda l: {x: T8.raw(nm(l, x)) for x in FF}; nxt = ex.submit(read, L0); R, t0 = {}, time.time()
    say(f"{BASE} の、部品ごとの効き方と誤差を調べます (手がかり {sum(int(d.n.sum()) for d in Ds)}語)")
    for l in range(LAYERS):
        g, w = norms(A, l), {x: load(A, nm(l, x)) for x in AT}
        XS = [[att(x.to(DEV).float(), g, w).to(BF).to("cpu") for x in X] for X in XS]; w = {x: load(A, nm(l, x)).to(BF) for x in FF}; free()
        if l >= L0:
            raw = nxt.result(); nxt = ex.submit(read, l + 1) if l + 1 < LAYERS else None; w8 = {x: decode(raw.pop(x), *T8.t[nm(l, x)][:2]).to(BF) for x in FF}; pn = g["post_ffw_norm"]; S = torch.zeros((4 + len(TH), NF), device=DEV); n, tot, err = 0, 0., 0.
            d8, dd = (w8["ffn_down"].float() * pn[:, None]).norm(dim=0), ((w["ffn_down"].float() - w8["ffn_down"].float()) * pn[:, None]).norm(dim=0); full = float((pn ** 2).sum())
            for D, X in zip(Ds, XS):
                for k, x in enumerate(X):
                    for y in (rms(x.to(DEV).float()) * g["ffn_norm"])[D.use(k, 0)].split(BB):
                        h8, h = mid(y, w8), mid(y, w); o8 = lin(h8, w8["ffn_down"]); q = 1 / ((o8 ** 2).mean(-1, keepdim=True) + 1e-20); a = (h8 * d8) ** 2 * q / full
                        S[0] += a.sum(0); S[1] += (((h - h8) * d8) ** 2 * q).sum(0) / full; S[2] += ((h * dd) ** 2 * q).sum(0) / full; S[3] += ((h8 * d8) * q.sqrt()).sum(0) / full ** .5
                        for j, t in enumerate(TH):
                            S[4 + j] += (a > t).sum(0)
                        b = rms(o8, 1e-8) * pn; err += float(((rms(lin(h, w["ffn_down"]), 1e-8) * pn - b) ** 2).sum()); tot += float((b ** 2).sum()); n += len(y)
            R[f"{l}"] = (S / n).cpu().numpy().astype(np.float32); R[f"err{l}"] = np.array([err / tot, n]); e = np.sort(R[f"{l}"][1] + R[f"{l}"][2])[::-1].cumsum(); m = np.sort(R[f"{l}"][0])[::-1].cumsum(); c = [int(NF * f) for f in (.05, .1, .2, .5, .7, .9)]
            say(f"  {l}層 誤差 {100 * err / tot:.2f}% (gate・up {100 * R[f'{l}'][1].sum():.2f} down {100 * R[f'{l}'][2].sum():.2f})  上位 5・10・20・50・70・90% の部品が占める割合: 誤差 " + "・".join(f"{100 * e[i] / e[-1]:.0f}" for i in c) + "  大きさ " + "・".join(f"{100 * m[i] / m[-1]:.0f}" for i in c) + f"  大きさの合計 {m[-1]:.2f}  ({time.time() - t0:.0f}秒、{vram()})"); del w8
        XS = [[ffn(x.to(DEV).float(), g, w).to(BF).to("cpu") for x in X] for X in XS]; del w; free()
    np.savez(ROOT / "loop" / f"parts-{BASE}.npz", **R); say("おわり")


if __name__ == "__main__":
    main()
