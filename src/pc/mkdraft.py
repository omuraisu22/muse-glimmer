#!/usr/bin/env python3
"""下書き係 (DFlash2) を、単語を11万語にしぼった Glimmer (V110 など) に合うように直す。
使い方: mkdraft.py 元の下書き係.gguf V110.gguf 残した単語の番号.npz 印の行.bin 出力.gguf [出力の表.bin]
- 単語ごとの表 (selector_*) と単語の一覧を、残した単語だけにする
- 「まだ決まっていない単語」の印 (201818) は残した単語に入っていないので、使わない印 <|vid_end|> の場所を借りる。
  単語の表 (V110 と同じもの) を下書き係に持たせて、そこだけ 201818 の中身にする。Glimmer のファイルは変えない
- 出力の表.bin があれば、よく使う単語だけの小さな出力の表を入れる (下書きの計算が GPU だけで終わる)"""
import struct, sys
import numpy as np

MASK = 110235  # <|vid_end|> の場所
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
BL = {21: (256, 110), 0: (1, 4), 1: (1, 2), 8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 16: (256, 66), 19: (256, 50), 27: (1, 8), 29: (256, 56)}


def read(path, whole=False):
    b = np.memmap(path, np.uint8, "r")
    h = b[:min(len(b), 60 << 20)].tobytes()
    p = [4]

    def u(c):
        v = struct.unpack_from("<" + c, h, p[0])[0]; p[0] += struct.calcsize("<" + c); return v

    def skip(t):
        if t == 8:
            n = u("Q"); p[0] += n
        elif t == 9:
            k = u("I"); n = u("Q")
            if k in SZ:
                p[0] += SZ[k] * n
            else:
                for _ in range(n):
                    skip(k)
        else:
            p[0] += SZ[t]
    u("I"); nt = u("Q"); nk = u("Q")
    kv = {}
    for _ in range(nk):
        a = p[0]; n = u("Q"); k = h[p[0]:p[0] + n].decode(); p[0] += n
        skip(u("I")); kv[k] = h[a:p[0]]  # 名前ごと、そのまま
    t = {}
    for _ in range(nt):
        n = u("Q"); nm = h[p[0]:p[0] + n].decode(); p[0] += n
        d = [u("Q") for _ in range(u("I"))]
        t[nm] = (d, u("I"), u("Q"))
    base = (p[0] + 31) // 32 * 32
    return b, kv, t, base


def main():
    src, tgt, keep, mask, out = sys.argv[1:6]
    keep = np.load(keep)["keep"]
    b, kv, t, base = read(src)
    tb, kt, tt, tbase = read(tgt)
    for k in list(kv):
        if k.startswith("tokenizer."):
            del kv[k]
    for k, v in kt.items():
        if k.startswith("tokenizer."):
            kv[k] = v
    s = lambda x: struct.pack("<Q", len(x)) + x.encode()
    kv["tokenizer.ggml.mask_token_id"] = s("tokenizer.ggml.mask_token_id") + struct.pack("<II", 4, MASK)
    T = []
    for nm, (d, ty, o) in t.items():
        n = int(np.prod(d)) // BL[ty][0] * BL[ty][1]
        x = np.asarray(b[base + o:base + o + n])
        if nm.startswith("selector_") and d[-1] == 202048:
            x = x.reshape(202048, -1)[keep]
            if nm == "selector_predecessor.weight":
                x[MASK] = np.asarray(b[base + o:base + o + n]).reshape(202048, -1)[201818]
            d = [d[0], len(keep)]
        T.append((nm, d, ty, np.ascontiguousarray(x)))
    d, ty, o = tt["token_embd.weight"]
    e = np.array(tb[tbase + o:tbase + o + d[0] * d[1] // BL[ty][0] * BL[ty][1]]).reshape(d[1], -1)
    e[MASK] = np.fromfile(mask, np.uint8)
    T.append(("token_embd.weight", d, ty, e.reshape(-1)))
    if len(sys.argv) > 6:  # 小さな出力の表: [行数 i32, 形式 i32] + 単語の番号 (i64) + 中身
        r = np.fromfile(sys.argv[6], np.uint8)
        n, ty = r[:8].view(np.int32)
        ids = r[8:8 + 8 * n]
        T.append(("output.weight", [6656, int(n)], int(ty), r[8 + 8 * n:]))
        T.append(("d2t", [int(n)], 27, ids))
        assert len(r) - 8 - 8 * n == n * 6656 // BL[int(ty)][0] * BL[int(ty)][1]
    h = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(T), len(kv)))
    for v in kv.values():
        h += v
    o = 0
    for nm, d, ty, x in T:
        h += s(nm) + struct.pack("<I", len(d)) + b"".join(struct.pack("<Q", int(i)) for i in d) + struct.pack("<IQ", ty, o)
        o = (o + x.nbytes + 31) // 32 * 32
    h += b"\0" * (-len(h) % 32)
    with open(out, "wb") as f:
        f.write(h)
        for nm, d, ty, x in T:
            f.write(memoryview(x).cast("B")); f.write(b"\0" * (-x.nbytes % 32))
    print("できました", out, len(T), "個の部品、", round(sum(x.nbytes for *_, x in T) / 2**20, 1), "MB")


if __name__ == "__main__":
    main()
