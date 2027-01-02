#!/usr/bin/env python3
"""前のほうの層 (0〜10層、FFN は CPU) が、最後のずれをどれだけ作っているか。前の層だけをいろいろな形に取りかえて、後ろはずっと同じモデルで流す。
TR_BASE のモデルで、前の層を a: 普段使う形 (部品しぼり＋見積もり TR_FRONT)、b: 部品しぼりなし、c: FFN だけ元の重み、d: 注意も元の重み。
e: 前は普段使う形で、後ろ (11〜51層) を全部元の重みにしたもの。結果は loop/front-result.json"""
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_attr import open_
import glimmer_side as sd

BASE, FRONT, N0 = env("TR_BASE", "V200"), env("TR_FRONT", "e7"), int(env("TR_N0", "11"))


def main():
    begin(); z = np.load(DATA); keep, tiny = z["keep"], int(env("V2_TEST", "0")) > 0; T8 = Gguf(Q8); A = open_(BASE, T8); LT = sd.Late(A); t0 = time.time(); Ds = [Docs(z, "val", pick=np.array([0, 9]) if tiny else None), Docs(z, "ev", pick=np.array([0, 20]) if tiny else None)]
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep)); uni = np.unique(np.concatenate([d.ids.ravel() for d in Ds])); small = A.t["token_embd.weight"][0][1] == len(keep); nm = lambda l, x: f"blk.{l}.{x}.weight"
    tab = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni); X0 = [d.embed(tab) for d in Ds]; del tab; free(); NM = {"a": "普段使う形", "b": "部品しぼりなし", "c": "前の FFN は元の重み", "d": "前は全部元の重み", "e": "前は普段使う形、後ろは全部元の重み"}; X = {k: [[x.clone() for x in Y] for Y in X0] for k in NM}; late = {}
    fs = Sparse(SPARSE, OUT / f"est-{FRONT}.pt"); G8, GA = [norms(T8, l) for l in range(LAYERS)], [norms(A, l) for l in range(LAYERS)]; ex = ThreadPoolExecutor(1); read = lambda l: {x: T8.raw(nm(l, x)) for x in AT + FF}; nxt = ex.submit(read, 0)
    for l in range(LAYERS):
        raw = nxt.result(); nxt = ex.submit(read, l + 1) if l + 1 < LAYERS else None
        for names in (AT, FF):
            w = {x: A.w(nm(l, x)).to(BF) for x in names}; w8 = {x: decode(raw.pop(x), *T8.t[nm(l, x)][:2]).to(BF) for x in names}; zs = fs.load(l) if names is FF and l in fs.l and l < N0 else None; lw = LT.load(l) if names is FF else None
            for v, Y in X.items():
                org = l < N0 and (v == "d" or v == "c" and names is FF) or l >= N0 and v == "e"; g, u = (G8[l], w8) if org else (GA[l], w)
                for j, D in enumerate(Ds):
                    for k in range(len(Y[j])):
                        x = Y[j][k].to(DEV).float()
                        if names is AT:
                            o = att(x, g, u) + (late.pop((v, j, k)).to(DEV).float() if (v, j, k) in late else 0)
                        else:
                            o = ffn(x, g, u, zs if v in "ae" and not org else None, D.ans(k))
                            if lw and not org:
                                c = sd.Late.of(lw, x, g)
                                if l >= sd.NOW:
                                    o = o + c
                                else:
                                    late[v, j, k] = c.to(BF).to("cpu")
                        Y[j][k] = o.to(BF).to("cpu")
            del w, w8, zs, lw; free()
        if l % 13 == 12:
            print(f"  {l + 1}/{LAYERS}層 {time.time() - t0:.0f}秒", flush=True)
    T = torch.load(OUT / "teacher.pt") if not tiny else {"val": X["d"][0], "ev": X["d"][1]}; O, on8, on = head(T8, keep), T8.w("output_norm.weight"), A.w("output_norm.weight"); J = {}
    for v, Y in X.items():
        new = on8 if v == "e" else on; rv, re = score(Ds[0], Y[0], T["val"], on8, O, new, pos), score(Ds[1], Y[1], T["ev"], on8, O, new, pos); J[NM[v]] = {"選ぶ用": rv.tolist(), "文章ごと": re.tolist(), "日本語か": Ds[1].ja.tolist()}; say(f"{BASE} {NM[v]}: 選ぶ用のずれ {rv[:, 0].mean():.4f}  採点用 {show(re, Ds[1].ja)}")
    f = ROOT / "loop" / "front-result.json"; A_ = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}; A_[BASE] = J; put(f, json.dumps(A_, ensure_ascii=False))


if __name__ == "__main__":
    main()
