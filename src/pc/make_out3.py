"""V110 の単語表 (Q4_K) から、候補を絞るための1bit版 out-1bit.bin を作る。"""
import struct, sys, numpy as np
src, wt, dst, D, RG = *sys.argv[1:4], int(sys.argv[4]), float(sys.argv[5])
f = open(src, "rb"); b = f.read(48 << 20); p = 4
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
def u(c):
    global p
    v = struct.unpack_from("<" + c, b, p)[0]; p += struct.calcsize("<" + c); return v
def skip(t):
    global p
    if t == 8: n = u("Q"); p += n
    elif t == 9:
        k, n = u("I"), u("Q")
        if k in SZ: p += SZ[k] * n
        else:
            for _ in range(n): skip(k)
    else: p += SZ[t]
u("I"); nt, nk = u("Q"), u("Q")
for _ in range(nk): skip(8); skip(u("I"))
T = {}
for _ in range(nt):
    n = u("Q"); nm = b[p:p + n].decode(); p += n; d = [u("Q") for _ in range(u("I"))]; T[nm] = (d, u("I"), u("Q"))
base = (p + 31) // 32 * 32
(E, V), t, o = T["output.weight"]; assert t == 12 and V % 32 == 0 and E % 256 == 0
rb = E // 256 * 144
def rows(i, n):
    f.seek(base + o + i * rb); x = np.frombuffer(f.read(n * rb), np.uint8).reshape(-1, 144)
    d = x[:, 0:2].copy().view("<f2").astype(np.float32); m = x[:, 2:4].copy().view("<f2").astype(np.float32); s = x[:, 4:16]
    a, c, e = s[:, 0:4], s[:, 4:8], s[:, 8:12]
    sc = np.concatenate([a & 63, (e & 15) | ((a >> 2) & 48)], 1).astype(np.float32); mn = np.concatenate([c & 63, (e >> 4) | ((c >> 2) & 48)], 1).astype(np.float32)
    q = x[:, 16:].reshape(-1, 4, 1, 32); q = np.concatenate([q & 15, q >> 4], 2).reshape(-1, 8, 32).astype(np.float32)
    return (q * (d * sc)[:, :, None] - (m * mn)[:, :, None]).reshape(n, E)
B = 1024
mu = np.zeros(E); c2 = np.zeros(E)
for i in range(0, V, B): w = rows(i, min(B, V - i)); mu += w.sum(0, dtype=np.float64); c2 += (w.astype(np.float64) ** 2).sum(0)
mu /= V; cr = np.sqrt(c2 / V - mu ** 2).astype(np.float32); mu = mu.astype(np.float32)
hw = (np.fromfile(wt, "<f2").astype(np.float32) * cr) ** 2; ix = np.sort(np.argsort(-hw, kind="stable")[:D]).astype("<i4"); G = D // 4; hd = hw[ix]; print("使う重みの割合", hd.sum() / hw.sum())
g = open(dst, "wb"); g.write(struct.pack("<8s4I2f", b"MUSEOUT3", V, E, D, 0, RG, 0.0).ljust(4096, b"\0")); g.write(mu.astype("<f4").tobytes()); g.write(cr[ix].astype("<f4").tobytes()); at = g.tell(); ts = np.zeros(V, "<f4"); g.write(ts.tobytes()); g.write(ix.tobytes()); g.write(b"\0" * (-g.tell() % 4096))
for i in range(0, V, B):
    w = ((rows(i, min(B, V - i)) - mu) / cr)[:, ix]; q = w >= 0; ts[i:i + B] = (np.abs(w) * hd).sum(1) / hd.sum()
    k = q.reshape(-1, G, 4).astype(np.uint8); k = k[..., 0] | k[..., 1] << 1 | k[..., 2] << 2 | k[..., 3] << 3
    k = k.reshape(-1, 32, G).transpose(0, 2, 1); g.write((k[:, 0::2] | (k[:, 1::2] << 4)).tobytes())
g.seek(at); g.write(ts.tobytes()); g.close(); print(V, E, ts[:4], mu[:3], cr[:3])
