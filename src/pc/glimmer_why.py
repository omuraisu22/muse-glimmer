#!/usr/bin/env python3
"""どこの圧縮が、最後の答えをどれだけ悪くしているかを調べる。いろいろな組み合わせを同時に流して、元のモデルとのずれを比べる。
結果は loop/why-result.json。元のモデルの最後の状態は glimmer/v2/teacher.pt に残して、あとの作業でも使う。"""
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *

IQ1 = {19, 29}
RES = ROOT / "loop" / "why-result.json"
END = int(env("V2_END", str(LAYERS)))  # 動作確認用


def main():
    begin()
    t0 = time.time()
    A, T8 = Gguf(OLD), Gguf(Q8)
    z = np.load(DATA)
    keep = z["keep"]
    ev, val = Docs(z, "ev"), Docs(z, "val")
    if int(env("V2_TEST", "0")):
        ev, val = Docs(z, "ev", pick=np.array([0, 1, 20, 21])), Docs(z, "val", pick=np.array([0, 9]))
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep))
    small = A.t["token_embd.weight"][0][1] == len(keep)
    uni = np.unique(np.concatenate([ev.ids.ravel(), val.ids.ravel()]))
    e8 = table([(T8, i) for i in uni], uni)
    eq = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni)
    ty = lambda l, x: A.t[f"blk.{l}.{x}.weight"][1]
    no = lambda l, x: False
    # 名前: (単語の表, 元の精度に戻す重み, 「効いている部品だけ」の計算を使うか)
    V = {"最速版 (V110)": (eq, no, False),
         "単語の表だけ元どおり": (e8, no, False),
         "注意だけ元どおり": (eq, lambda l, x: x in AT, False),
         "注意のうち1bitの重みだけ元どおり": (eq, lambda l, x: x in AT and ty(l, x) in IQ1, False),
         "FFNだけ元どおり": (eq, lambda l, x: x in FF, False),
         "20 tok/s版": (eq, no, True)}
    f = OUT / "why.pt"
    if f.exists():
        st = torch.load(f)
        l0, TX, TV, X = st["l"], st["t"], st["v"], st["x"]
    else:
        l0, TX, TV, X = 0, ev.embed(e8), val.embed(e8), {k: ev.embed(v[0]) for k, v in V.items()}
    sp = Sparse(SPARSE)
    say(f"{len(V)}通りの組み合わせを、文章{len(ev.n)}本で比べます (約20分)")
    ex = ThreadPoolExecutor(1)
    read = lambda l: {x: T8.raw(f"blk.{l}.{x}.weight") for x in AT + FF}
    nxt, t1 = ex.submit(read, l0) if l0 < END else None, time.time()
    for l in range(l0, END):
        n_ = lambda x: f"blk.{l}.{x}.weight"
        g, raw = norms(A, l), nxt.result()
        nxt = ex.submit(read, l + 1) if l + 1 < END else None
        for names in (AT, FF):
            w8 = {x: decode(raw.pop(x), *T8.t[n_(x)][:2]).to(BF) for x in names}
            wa = {x: A.w(n_(x)).to(BF) for x in names}
            zs = sp.load(l) if names is FF and l in sp.l else None

            def go(D, S, w, s=False):
                for k in range(len(S)):
                    x = S[k].to(DEV).float()
                    y = att(x, g, w) if names is AT else ffn(x, g, w, zs if s else None, D.ans(k) if s and zs is not None else None)
                    S[k] = y.to(BF).to("cpu")
            go(ev, TX, w8); go(val, TV, w8)
            for k, (_, f8, s) in V.items():
                go(ev, X[k], {x: (w8 if f8(l, x) else wa)[x] for x in names}, s)
            del w8, wa, zs
            free()
        if l % 13 == 12 or l == END - 1:
            save(dict(l=l + 1, t=TX, v=TV, x=X), f)
        if l % 4 == 3 or l == END - 1:
            say(f"  {l + 1}/{END}層 (あと約{(time.time() - t1) / (l + 1 - l0) * (END - l - 1) / 60:.0f}分、{vram()})")
    if END < LAYERS:
        return
    save(dict(ev=TX, val=TV), OUT / "teacher.pt")
    O, on = head(T8, keep), A.w("output_norm.weight")
    R = {}
    for k in V:
        r = score(ev, X[k], TX, on, O, pos=pos)
        R[k] = r.tolist()
        say(f"  {k:<18} {show(r, ev.ja)}")
    r = score(ev, TX, TX, on, O, pos=pos)
    R["元のモデル"] = r.tolist()
    R["日本語か"] = ev.ja.tolist()
    say(f"文章の当てやすさ (NLL、小さいほど良い): " + "、".join(f"{k} {np.array(v)[:, 2].mean():.3f}" for k, v in R.items() if k != "日本語か"))
    put(RES, json.dumps(R, ensure_ascii=False, indent=1))
    say(f"調べ終わりました ({(time.time() - t0) / 60:.0f}分)")


if __name__ == "__main__":
    main()
