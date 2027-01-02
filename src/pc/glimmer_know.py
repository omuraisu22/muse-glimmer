#!/usr/bin/env python3
"""短い答えの知識の質問 (loop/glimmer-know.npz、日本語 315問・英語 78問) で、正しい答えをどれだけ言えるかを、モデルごとに測る。
34本の文章に質問と正しい答えを並べて読ませ、答えの語を、そのモデルが一番に選ぶか (正解)、どれくらいの確率をつけるかを見る。文章を書かせないので、運のばらつきがない。
TR_LIST=V141,V161,IQ3,V141+e7 のように並べる。元のモデル (Q8) は、はじめに1回だけ測る。結果は loop/know-result.json に足していく。TR_STAGE=show なら、結果を並べるだけ"""
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_attr import open_
from glimmer_eval import load

RES = ROOT / "loop" / "know-result.json"


def show_(R, z):
    ja, q, a = z["kn_j"], z["kn_q"], z["kn_a"]; b = R["Q8"]; t = {}
    for k, r in R.items():
        g = {i: (ok, lp) for i, ok, lp in r}; B = {i: (ok, lp) for i, ok, lp in b}; o = []
        for nm, s in (("日本語", True), ("英語", False)):
            I = [i for i in g if bool(ja[i]) == s]; d = np.array([g[i][1] - B[i][1] for i in I])
            o.append(f"{nm} {sum(g[i][0] for i in I)}/{len(I)}問  答えの確率 (対数) 元との差 {d.mean():+.3f}±{d.std() / len(d) ** .5:.3f}  元は正解で、まちがえた {sum(B[i][0] and not g[i][0] for i in I)}問、逆 {sum(g[i][0] and not B[i][0] for i in I)}問")
        t[k] = o; say(f"{k:<9} " + "  ／  ".join(o))


def main():
    z = np.load(ROOT / "loop" / "glimmer-know.npz"); R = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    if env("TR_STAGE", "") == "show":
        return show_(R, z)
    begin(); keep = np.load(DATA)["keep"]; D, T8 = Docs(z, "kn"), Gguf(Q8); sp = z["kn_span"]
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep)); uni = np.unique(D.ids); ex = ThreadPoolExecutor(1)
    at = {int(i): (k, j) for k, (I, _) in enumerate(D.b) for j, i in enumerate(I)}  # 文章の番号 → どの組の何本目か
    for name in ["Q8"] + [x for x in env("TR_LIST", "").split(",") if x]:
        if name in R:
            continue
        t0 = time.time(); k_, _, sparse = name.partition("+"); A = T8 if name == "Q8" else open_(k_, T8); small = A.t["token_embd.weight"][0][1] == len(keep)
        X = D.embed(table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni)); S = Sparse(SPARSE, OUT / f"est-{sparse}.pt" if sparse != "20" else None) if sparse else None
        nm = lambda l, x: f"blk.{l}.{x}.weight"; g_ = [norms(A, l) for l in range(LAYERS)]  # 先読みと同時に同じファイルを読まないように、先に全部読む
        read = lambda l: {x: T8.raw(nm(l, x)) for x in AT + FF}; nxt = ex.submit(read, 0) if name == "Q8" else None
        for l in range(LAYERS):
            raw = nxt.result() if nxt else None; nxt = ex.submit(read, l + 1) if raw and l + 1 < LAYERS else None
            for names in (AT, FF):
                w = {x: decode(raw.pop(x), *T8.t[nm(l, x)][:2]).to(BF) if raw else load(A, nm(l, x)) for x in names}; zs = S.load(l) if S and names is FF and l in S.l else None
                for i in range(len(X)):
                    x = X[i].to(DEV).float(); X[i] = (att(x, g_[l], w) if names is AT else ffn(x, g_[l], w, zs, D.ans(i) if zs is not None else None)).to(BF).to("cpu")
                del w, zs; free()
            if l % 13 == 12:
                print(f"  {name} {l + 1}/{LAYERS}層 {time.time() - t0:.0f}秒", flush=True)
        O, on, r = head(T8, keep), A.w("output_norm.weight"), []
        for d, s, e, i in sp.tolist():
            k, j = at[d]; q = logp(lin(rms(X[k][j, s - 1:e - 1].to(DEV)) * on, O)); y = torch.from_numpy(pos[D.ids[d, s:e]]).to(DEV)
            r.append((i, bool((q.argmax(-1) == y).all()), float(q.gather(1, y[:, None]).sum())))
        R[name] = r; del O; free(); put(RES, json.dumps(R, ensure_ascii=False)); print(f"  {name} {time.time() - t0:.0f}秒", flush=True)
    show_(R, z)


if __name__ == "__main__":
    main()
