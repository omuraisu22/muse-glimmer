#!/usr/bin/env python3
"""glimmer_remake.py (と、その学習 glimmer_learn.py) が作った重みのフォルダから、llama.cpp で読む GGUF を作る。
2.06bit → IQ2_XXS の入れ物 (tr3)、1.56bit → IQ1_S の入れ物、3.06bit (2枚重ね) → IQ3_XXS の入れ物 (p15)。k と v は Q4_K・Q5_K のまま。
どれも入力側を回転してあるので、MUSE_TR_ALL=1 の DLL でしか動かない。フォルダにない重み (0〜10層の FFN など) は、もとのモデルから写す。
TR_NAME=V161。できたもの: glimmer/Muse-Glimmer-1.5-30B-R-<名前>.gguf"""
import hashlib
from glimmer_core import *
from glimmer_remake import Patched, unpack2, SG
import glimmer_make as gm
import glimmer_p15 as p15


def body(q):
    """置いてある重み → (GGUF の型の番号, バイト列)"""
    if "ggml" in q:
        return q["t"], q["ggml"].numpy().view(np.uint8).reshape(-1)
    (C, R), r = q["d"][:2], tuple(q["r"]); P = [(unpack2(o), s.to(DEV).float()) for o, s in q["s"]]
    assert q["rot"] and q.get("order") is None
    if r == (2,):
        return 16, gm.pack(P[0][0], P[0][1] / gm.UNIT).contiguous().cpu().numpy().reshape(-1)
    return {1: 19, 2: 18}[len(P)], p15.pack(P, R, C // 256).cpu().numpy()


def main():
    begin()
    name = env("TR_NAME", "V161"); T8 = Gguf(Q8); A = Patched(OUT / name, T8); base = Gguf(A.path); t0 = time.time()
    sg = {n: hashlib.md5(bytes((SG[n] > 0).to(torch.uint8).cpu().tolist())).hexdigest()[:8] for n in (E, 4096, NF)}
    if sg != {6656: "f4664e62", 4096: "970e2434", 19968: "043a0441"}:  # src/gpu/rot-signs.h と同じ符号か
        raise RuntimeError(f"回転の符号が、GPU の計算と違います {sg}")
    T = {}  # 名前 → (型、大きさ)
    for nm, (d, t, _) in base.t.items():
        if nm in A.take:
            q = torch.load(A.dir / nm, map_location="cpu"); t = q["t"] if "ggml" in q else {(2,): 16, (1.5,): 19, (1.5, 1.5): 18}[tuple(q["r"])]
        T[nm] = (d, t, int(np.prod(d)) // TYPES[t][1] * TYPES[t][2])
    # 見出し: 設定はそのまま写し、重みの一覧だけ作り直す
    al = lambda n: (n + 31) // 32 * 32; info, at = b"", 0
    for nm, (d, t, n) in T.items():
        e = nm.encode(); info += struct.pack("<Q", len(e)) + e + struct.pack("<I", len(d)) + struct.pack(f"<{len(d)}Q", *d) + struct.pack("<IQ", t, at); at = al(at + n)
    with open(A.path, "rb") as f:
        magic = f.read(8)
    nk, kv = base.kv; h = magic + struct.pack("<QQ", len(T), nk) + kv + info; h += b"\0" * (al(len(h)) - len(h))
    o = G / f"Muse-Glimmer-1.5-30B-R-{name}.gguf"; p = Path(str(o) + ".part"); gpu = 0
    say(f"{o.name} を書き出しています ({(len(h) + at) / 2**30:.2f}GB)")
    with open(p, "wb") as f:
        f.write(h)
        for nm, (d, t, n) in T.items():
            if nm in A.take:
                t1, b = body(torch.load(A.dir / nm, map_location="cpu")); assert t1 == t, nm
            elif t == 0 and (nm == "output_norm.weight" or nm.split(".")[-2] in NORM):
                b = A.w(nm).float().cpu().numpy().view(np.uint8)
            else:
                b = base.raw(nm)
            assert len(b) == n, (nm, len(b), n)
            f.write(memoryview(b).cast("B")); f.write(b"\0" * (al(n) - n)); l = int(nm.split(".")[1]) if nm.startswith("blk.") else -1
            gpu += n if l >= 11 or l >= 0 and ".ffn_" not in nm else 0
    N_ = Gguf(p)
    for nm in ("blk.0.attn_q.weight", "blk.30.ffn_down.weight", "blk.51.attn_output.weight", "token_embd.weight"):  # 場所がずれていないか
        if nm in N_.t:
            assert N_.t[nm][:2] == (T[nm][0], T[nm][1]) and N_.size(nm) == T[nm][2]; want = body(torch.load(A.dir / nm, map_location="cpu"))[1] if nm in A.take else base.raw(nm); assert np.array_equal(N_.raw(nm), want), nm
    N_.f.close(); os.replace(p, o)
    say(f"できました: {o.name}  全体 {(len(h) + at) / 1e6:.0f}MB、GPU に置く分 {gpu / 1e6:.0f}MB ({(time.time() - t0) / 60:.0f}分)")


if __name__ == "__main__":
    main()
