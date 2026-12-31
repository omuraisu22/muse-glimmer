#!/usr/bin/env python3
"""モデルのファイルの賢さを、元のモデルとのずれで測る。TR_LIST に、測るものを「,」で並べる (IQ3=最初の3bit版、UMIX=Glimmer-smart、V110、V130 など)。
結果は loop/eval-result.json に足していく。"""
from glimmer_core import *

RES = ROOT / "loop" / "eval-result.json"
FILES = {"IQ3": r"D:\MuseWorkspace\glimmer-old\Muse-Glimmer-1.5-30B-IQ3_XXS.gguf", "V110": str(OLD)}


def find(k):
    if k in FILES:
        return Path(FILES[k])
    p = [f for r in (G, Path(r"D:\MuseWorkspace")) for f in r.rglob(f"Muse-Glimmer-1.5-30B-*{k}.gguf")]
    return p[0] if p else None


def main():
    begin()
    z = np.load(DATA)
    keep = z["keep"]
    ev, val = Docs(z, "ev"), Docs(z, "val")
    T8 = Gguf(Q8)
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep))
    uni = np.unique(np.concatenate([ev.ids.ravel(), val.ids.ravel()]))
    T = torch.load(OUT / "teacher.pt")
    R = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    for k in env("TR_LIST", "IQ3").split(","):
        p, _, sparse = k.partition("+")  # +20 = 「効いている部品だけ」の計算つき、+名前 = 見積もりを作り直したもの (est-名前.pt)
        p = find(p)
        if k in R or p is None:
            say(f"{k}: {'測定ずみ' if k in R else 'ファイルが見つかりません'}"); continue
        A, t0 = Gguf(p), time.time()
        small = A.t["token_embd.weight"][0][1] == len(keep)
        e = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni)
        XE, XV, sp = ev.embed(e), val.embed(e), Sparse(SPARSE, OUT / f"est-{sparse}.pt" if sparse != "20" else None) if sparse else None
        for l in range(LAYERS):
            n_ = lambda x: f"blk.{l}.{x}.weight"
            g = norms(A, l)
            for names in (AT, FF):
                w = {x: load(A, n_(x)) for x in names}
                zs = sp.load(l) if sp and names is FF and l in sp.l else None
                for D, S in ((ev, XE), (val, XV)):
                    for i in range(len(S)):
                        x = S[i].to(DEV).float()
                        S[i] = (att(x, g, w) if names is AT else ffn(x, g, w, zs, D.ans(i) if zs is not None else None)).to(BF).to("cpu")
                del w, zs; free()
            if l % 13 == 12:
                print(f"  {k} {l + 1}/{LAYERS}層 {time.time() - t0:.0f}秒", flush=True)
        O, on, new = head(T8, keep), T8.w("output_norm.weight"), A.w("output_norm.weight")
        r = score(ev, XE, T["ev"], on, O, new, pos)
        R[k] = {"文章ごと": r.tolist(), "選ぶ用": score(val, XV, T["val"], on, O, new, pos).tolist(), "GB": p.stat().st_size / 2**30}
        R["日本語か"] = ev.ja.tolist()
        del O; free()
        put(RES, json.dumps(R, ensure_ascii=False, indent=1))
        say(f"{k:<10} {show(r, ev.ja)}")


def load(A, nm):  # V130 などの、自作の形式の FFN も読む
    d, t, _ = A.t[nm]
    if t == 16 and ".ffn_" in nm and "-TR-" in str(A.path):
        from glimmer_make import dense
        return dense(torch.from_numpy(A.raw(nm)).view(d[1], -1))
    return A.w(nm).to(BF)


if __name__ == "__main__":
    main()
