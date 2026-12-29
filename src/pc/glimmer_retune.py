#!/usr/bin/env python3
"""Glimmer の IQ2_XXS の重みを、容量も形式も変えずに選び直して、元のモデル (Q8_0) とのずれを減らす。
「効いている部品だけ計算」する20tok/s版の計算のずれも入れて選び直すので、そのぶんの劣化も後ろの層で取り戻す。
読むだけ: V110 (今の最速版のモデル) と D: の Q8_0、llama-20 の補助ファイル。書くのは glimmer/retune/ と、できあがりの V120 だけ。
途中で止めても、選び直したぶんは残り、次に起動すると続きから始まる。
"""
import ctypes, json, os, shutil, struct, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(os.environ.get("RETUNE_ROOT", r"C:\MuseWorkspace"))
G = ROOT / "glimmer"
OLD = Path(os.environ.get("RETUNE_OLD", str(Path(r"D:\MuseWorkspace\glimmer-old\to-hdd-1229\glimmer\Muse-Glimmer-1.5-30B-MIX-V110.gguf"))))
Q8 = Path(os.environ.get("RETUNE_Q8", r"D:\MuseWorkspace\glimmer-src\Muse-Glimmer-1.5-30B-Q8_0.gguf"))
NEW = Path(os.environ.get("RETUNE_NEW", str(G / "Muse-Glimmer-1.5-30B-MIX-V120.gguf")))
DLL = os.environ.get("RETUNE_DLL", str(G / "llama-fast" / "ggml-base.dll"))
DATA = Path(os.environ.get("RETUNE_DATA", str(ROOT / "loop" / "retune-data.npz")))
SPARSE = Path(os.environ.get("RETUNE_SPARSE", str(G / "llama-20" / "muse-ffn.bin")))
OUT = Path(os.environ.get("RETUNE_OUT", str(G / "retune")))
TEST = int(os.environ.get("RETUNE_TEST", "0"))  # 動作確認用: 行数をこの数に減らし、1層だけ
LAYERS, E, NF, TN = 52, 6656, 19968, 448
SCALE, CAP = 0.1961161345243454, 20.0
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BF = torch.bfloat16
torch.set_grad_enabled(False)
TYPES = {0: ("f32", 1, 4), 8: ("q8_0", 32, 34), 10: ("q2_K", 256, 84), 11: ("q3_K", 256, 110), 12: ("q4_K", 256, 144), 13: ("q5_K", 256, 176), 14: ("q6_K", 256, 210), 16: ("iq2_xxs", 256, 66),
         17: ("iq2_xs", 256, 74), 18: ("iq3_xxs", 256, 98), 19: ("iq1_s", 256, 50), 21: ("iq3_s", 256, 110), 22: ("iq2_s", 256, 82), 23: ("iq4_xs", 256, 136), 29: ("iq1_m", 256, 56)}
if os.name == "nt":
    os.add_dll_directory(str(Path(DLL).parent))
LIB = ctypes.CDLL(DLL)


class Gguf:
    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def __init__(self, path):
        self.f = open(path, "rb", buffering=0)
        b = self.f.read(40 << 20)
        self.p = 4

        def u(c):
            v = struct.unpack_from("<" + c, b, self.p)[0]
            self.p += struct.calcsize("<" + c)
            return v

        def skip(t):
            if t == 8:
                n = u("Q"); self.p += n
            elif t == 9:
                k = u("I"); n = u("Q")
                if k in self.SZ:
                    self.p += self.SZ[k] * n
                else:
                    for _ in range(n):
                        skip(k)
            else:
                self.p += self.SZ[t]
        u("I"); nt = u("Q"); nk = u("Q")
        for _ in range(nk):
            skip(8); skip(u("I"))
        self.t = {}
        for _ in range(nt):
            n = u("Q"); nm = b[self.p:self.p + n].decode(); self.p += n
            d = [u("Q") for _ in range(u("I"))]
            self.t[nm] = (d, u("I"), u("Q"))
        self.base = (self.p + 31) // 32 * 32

    def size(self, nm):
        d, t, _ = self.t[nm]
        return int(np.prod(d)) // TYPES[t][1] * TYPES[t][2]

    def raw(self, nm, at=0, n=None):
        n = self.size(nm) if n is None else n
        b = np.empty(n, np.uint8)
        m, g = memoryview(b), 0
        self.f.seek(self.base + self.t[nm][2] + at)
        while g < n:
            k = self.f.readinto(m[g:g + (64 << 20)])
            if not k:
                raise EOFError(nm)
            g += k
        return b


def decode(b, d, t):
    """量子化されたバイト列を GPU の bfloat16 (Q8_0 と F32 は float32) に戻す"""
    n = int(np.prod(d))
    shape = (d[1], d[0]) if len(d) > 1 else (d[0],)
    if t == 0:
        return torch.from_numpy(b.view(np.float32).copy()).to(DEV)
    if t == 8:
        o = torch.empty(shape, dtype=torch.float32, device=DEV)
        v = o.view(-1, 32)
        s = b.reshape(-1, 34)
        for i in range(0, len(s), 1 << 20):
            c = torch.from_numpy(s[i:i + (1 << 20)].copy()).to(DEV)
            v[i:i + (1 << 20)] = c[:, :2].contiguous().view(torch.float16).float() * c[:, 2:].contiguous().view(torch.int8).float()
        return o
    nm, bs, by = TYPES[t]
    fn = getattr(LIB, "dequantize_row_" + nm)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    o = torch.empty(shape, dtype=BF, device=DEV)
    step = 1 << 24
    buf = np.empty(min(step, n), np.float32)
    for i in range(0, n, step):
        k = min(step, n - i)
        fn(b.ctypes.data + i // bs * by, buf.ctypes.data, k)
        o.view(-1)[i:i + k] = torch.from_numpy(buf[:k]).to(DEV).to(BF)
    return o


# ---- IQ2_XXS: 256個ごとに倍率 d、32個ごとに 4bit の倍率、8個ごとに格子番号 (8bit) と符号 (7bit、8個目は偶数個になるように決まる)
def tables():
    b = np.zeros(66, np.uint8)
    b[:2] = np.frombuffer(np.float16(1).tobytes(), np.uint8)
    o = np.empty(256, np.float32)
    fn = LIB.dequantize_row_iq2_xxs
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    g = np.empty((256, 8), np.float32)
    for i in range(0, 256, 4):
        b[2:6] = [i, i + 1, i + 2, i + 3]
        fn(b.ctypes.data, o.ctypes.data, 256)
        g[i:i + 4] = o[:32].reshape(4, 8)
    return torch.from_numpy(g).to(DEV)


GRID = tables()
POW = (2 ** torch.arange(7, device=DEV)).int()


class Codes:
    def __init__(self, b, R, C):
        s = torch.from_numpy(b.reshape(R, C // 256, 66).copy())
        self.R, self.C = R, C
        self.head = s[:, :, :2].clone()
        self.d = s[:, :, :2].contiguous().view(torch.float16).view(R, C // 256).float().to(DEV)
        w = s[:, :, 2:].contiguous().view(R, C // 256, 8, 8)
        self.grid = w[..., :4].contiguous().to(DEV)
        u = w[..., 4:].contiguous().view(torch.int32).view(R, C // 256, 8).to(DEV)
        self.ls = ((u >> 28) & 15).to(torch.int8)
        self.sg = torch.stack([(u >> 7 * l) & 127 for l in range(4)], -1).to(torch.uint8)

    def copy(self):
        return self.grid.clone(), self.ls.clone(), self.sg.clone()

    def restore(self, s):
        self.grid, self.ls, self.sg = s

    def dense(self, i, j):  # i〜j行を float に
        g = GRID[self.grid[i:j].long()]
        s = self.sg[i:j].int()
        bit = (s[..., None] >> torch.arange(7, device=DEV).int()) & 1
        neg = torch.cat((bit, bit.sum(-1, keepdim=True) & 1), -1).bool()
        k = self.d[i:j, :, None] * (2 * self.ls[i:j].float() + 1)
        return (torch.where(neg, -g, g) * k[..., None, None]).reshape(j - i, self.C)

    def full(self, dtype=BF):
        o = torch.empty((self.R, self.C), dtype=dtype, device=DEV)
        for i in range(0, self.R, 1024):
            o[i:i + 1024] = self.dense(i, min(self.R, i + 1024)).to(dtype)
        return o

    def bytes(self):
        u = self.ls.int() << 28
        for l in range(4):
            u = u | (self.sg[..., l].int() << 7 * l)
        w = torch.cat((self.grid.cpu(), u.cpu().view(self.R, self.C // 256, 8, 1).contiguous().view(torch.uint8)), -1)
        return torch.cat((self.head, w.reshape(self.R, self.C // 256, 64)), -1).numpy().tobytes()


def tune(w, q, H, B, sweeps):
    """tr(r H r') - 2 tr(r B') を小さくする (r = q - w)。行はすべて同時に、列は32個ずつ順番に"""
    R, C = w.shape
    r = torch.empty_like(w)
    for i in range(0, R, 1024):
        r[i:i + 1024] = q.dense(i, min(R, i + 1024)) - w[i:i + 1024]
    g = r @ H
    if B is not None:
        g -= B
    dot = lambda a, b: sum(float((a[i:i + 1024] * b[i:i + 1024]).sum()) for i in range(0, R, 1024))
    goal = lambda: dot(r, g) - (0 if B is None else dot(r, B))
    hist = [goal()]
    off = torch.tensor([-1, 0, 1], device=DEV)
    G2, GT, rows = GRID ** 2, GRID.T.contiguous(), torch.arange(R, device=DEV)
    for _ in range(sweeps):
        for c in range(C // 256):
            a = c * 256
            Hc = H[a:a + 256]
            Hcc = Hc[:, a:a + 256]
            gg = g[:, a:a + 256].clone()
            D = torch.zeros((R, 256), device=DEV)
            for k in range(8):
                o = 32 * k
                H32 = Hcc[o:o + 32, o:o + 32]
                h32 = H32.diagonal()
                rk = r[:, a + o:a + o + 32]
                cur = w[:, a + o:a + o + 32] + rk
                L = q.ls[:, c, k, None].int() + off
                ok = (L >= 0) & (L <= 15)
                s = q.d[:, c, None] * (2 * L + 1)
                lg = gg[:, None, o:o + 32].repeat(1, 3, 1)
                dj = torch.zeros((R, 3), device=DEV)
                X, GI, SG = [], [], []
                for l in range(4):
                    f = 8 * l
                    h, z = h32[f:f + 8], cur[:, None, f:f + 8]
                    t = z - lg[:, :, f:f + 8] / h
                    neg, p = t < 0, t.abs() * h
                    flip = F.one_hot(p.argmin(-1), 8).bool() & ((neg.sum(-1) & 1) == 1)[..., None]
                    neg, p = neg ^ flip, torch.where(flip, -p, p)
                    gi = ((p @ GT) * (-2 * s[..., None]) + (G2 @ h) * (s * s)[..., None]).argmin(-1)
                    v = GRID[gi] * s[..., None]
                    x = torch.where(neg, -v, v) - z
                    xh = x @ H32[f:f + 8]
                    dj += (x * (2 * lg[:, :, f:f + 8] + xh[:, :, f:f + 8])).sum(-1)
                    lg += xh
                    X.append(x); GI.append(gi); SG.append((neg[..., :7].int() * POW).sum(-1))
                dj = torch.where(ok, dj, torch.full_like(dj, float("inf")))
                best, bi = dj.min(1)
                take = best < -1e-9
                dx = torch.cat(X, -1)[rows, bi] * take[:, None]
                q.grid[:, c, k] = torch.where(take[:, None], torch.stack(GI, -1)[rows, bi].to(torch.uint8), q.grid[:, c, k])
                q.sg[:, c, k] = torch.where(take[:, None], torch.stack(SG, -1)[rows, bi].to(torch.uint8), q.sg[:, c, k])
                q.ls[:, c, k] = torch.where(take, L[rows, bi].to(torch.int8), q.ls[:, c, k])
                rk += dx
                gg += dx @ Hcc[o:o + 32]
                D[:, o:o + 32] = dx
            g.addmm_(D, Hc)
        hist.append(goal())
    return hist


# ---- モデルの計算 (層ごと)
def rms(x, e=1e-5):
    x = x.float()
    return x * torch.rsqrt((x ** 2).mean(-1, keepdim=True) + e)


def lin(x, w):
    return F.linear(x.to(BF), w.to(BF) if w.dtype != BF else w).float()


def rope(x):
    D = x.shape[-1]
    t = torch.arange(x.shape[2], device=DEV).float()[:, None]
    f = 500000.0 ** (-torch.arange(0, D, 2, device=DEV).float() / D)
    c, s = torch.cos(t * f), torch.sin(t * f)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)


def heads(x, g):  # 注意の出力をまとめる前 (attn_output の入力)
    B = x.shape[0]
    q = rope(rms(lin(x, g["attn_q"]).view(B, TN, 32, 128).transpose(1, 2)) * g["attn_q_norm"])
    k = rope(rms(lin(x, g["attn_k"]).view(B, TN, 2, 128).transpose(1, 2)) * g["attn_k_norm"])
    v = lin(x, g["attn_v"]).view(B, TN, 2, 128).transpose(1, 2)
    o = F.scaled_dot_product_attention(q, k.repeat_interleave(16, 1), v.repeat_interleave(16, 1), is_causal=True)
    return o.transpose(1, 2).reshape(B, TN, 4096) * torch.sigmoid(lin(x, g["attn_gate"]))


def mid(x, g):
    return F.silu(lin(x, g["ffn_gate"])) * lin(x, g["ffn_up"])


BS = 8
KAPPA = 0.85  # 前の層までのずれを、どのくらい取り戻しにいくか


def damp(H, alpha, lam):
    d = H.diagonal().clone()
    H *= 1 - alpha
    H.diagonal().copy_(d + lam * d.mean())


def moments(fq, f8, n, C, alpha, lam):
    """入力の相関 H と、元のモデルとの入力の差 M = E[(y8 - yq) yq'] を集める"""
    H = torch.zeros((C, C), device=DEV); M = torch.zeros((C, C), device=DEV); m = 0
    for i in range(0, n, BS):
        a = fq(i, min(n, i + BS))[:, 4:].reshape(-1, C)
        b = f8(i, min(n, i + BS))[:, 4:].reshape(-1, C) - a
        H.addmm_(a.T, a); M.addmm_(b.T, a); m += len(a)
    H /= m; M /= m
    damp(H, alpha, lam)
    return H, M


def moments_down(fq, f8, w8, n, C, alpha, lam):
    """down 用 (入力が19968個)。差は出力の側で集めて、GPUのメモリを節約する"""
    H = torch.zeros((C, C), device=DEV); B = torch.zeros((w8.shape[0], C), device=DEV); m = 0
    for i in range(0, n, BS // 2):
        j = min(n, i + BS // 2)
        a = fq(i, j)[:, 4:].reshape(-1, C)
        e = lin(f8(i, j)[:, 4:].reshape(-1, C) - a, w8)
        H.addmm_(a.T, a); B.addmm_(e.T, a); m += len(a)
    H /= m; B /= m
    damp(H, alpha, lam)
    return H, B


class Check:
    """確認用の文章での、元のモデルの出力とのずれ"""

    def __init__(self, fq, f8, w8, n0, n1):
        self.a, self.t, self.s = [], [], 0.0
        for i in range(n0, n1, BS // 2):
            j = min(n1, i + BS // 2)
            t = lin(f8(i, j), w8)
            self.s += float((t ** 2).sum())
            self.a.append(fq(i, j).to(BF).cpu()); self.t.append(t.to(BF).cpu())

    def __call__(self, w):
        R = w.shape[0]
        return sum(float(((lin(a.to(DEV), w) - t[..., :R].to(DEV)) ** 2).sum()) for a, t in zip(self.a, self.t)) / self.s


class Sparse:
    """20tok/s版の計算: ゲートが大きい部品だけ正確に計算し、残りは見積もりで足す"""

    def __init__(self, path):
        self.m = np.memmap(path, np.uint8, "r")
        h = self.m[:4096].tobytes()
        assert h[:8] == b"MUSEFFN3", path
        self.n, _, _, self.K = struct.unpack_from("<4I", h, 8)
        self.l = {struct.unpack_from("<I", h, 88 + 16 * i)[0]: struct.unpack_from("<IQ", h, 92 + 16 * i) for i in range(self.n)}

    def load(self, l):
        R, p = self.l[l]
        K = self.K
        nf = 4 * E + 6 * NF + 16 + R + K * (NF + E + R)
        a = torch.from_numpy(np.frombuffer(self.m[p:p + nf * 4].tobytes(), np.float32).copy()).to(DEV)
        at = [0]

        def t(n):
            at[0] += n
            return a[at[0] - n:at[0]]
        z = dict(xin=t(E), out=t(E), sc=t(NF), tu=t(NF), td=t(NF), thr=t(16))
        t(E); t(E); t(NF); t(NF); t(NF)
        ps = t(R)
        z["mean"], z["con"], ms = t(NF), t(E), t(R)
        q = torch.from_numpy(np.frombuffer(self.m[p + nf * 4:p + nf * 4 + 2 * R * E].tobytes(), np.int8).copy()).to(DEV).view(2, R, E).float()
        z["P"], z["M"] = q[0] * ps[:, None], q[1] * ms[:, None]
        r0 = p + (nf * 4 + (K + 1) * R * E + 4095) // 4096 * 4096 + NF * E // 8
        z["u"], z["d"] = torch.empty((NF, E), dtype=BF, device=DEV), torch.empty((NF, E), dtype=BF, device=DEV)
        for i in range(0, NF, 2048):
            j = min(NF, i + 2048)
            b = torch.from_numpy(np.frombuffer(self.m[r0 + i * E:r0 + j * E].tobytes(), np.uint8).copy()).to(DEV).view(j - i, 2, E // 64, 32)
            b = (torch.cat((b & 15, b >> 4), 3).view(j - i, 2, E).float() - 8)
            z["u"][i:j] = (b[:, 0] * z["tu"][i:j, None]).to(BF); z["d"][i:j] = (b[:, 1] * z["td"][i:j, None]).to(BF)
        k = float(z["thr"][0]) / z["sc"].clamp_min(1e-12)
        v = k.clamp_min(1.0)
        for _ in range(60):
            v = k * (1 + torch.exp(-v))
        z["gt"], z["dT"] = v, z.pop("d").T.contiguous()
        return z

    @staticmethod
    def run(z, y, gate):
        g = lin(y, gate)
        a = F.silu(g) * lin(y * z["xin"], z["u"])
        o = lin((a - z["mean"]) * (g >= z["gt"]), z["dT"])
        return (o + (y @ z["P"].T) @ z["M"] + z["con"]) * z["out"]


def say(*a, **k):  # 画面と記録の両方に書く
    k.pop("flush", None)
    print(*a, flush=True, **k)
    try:
        with open(OUT / "log.txt", "a", encoding="utf-8") as f:
            print(time.strftime("%H:%M:%S"), *a, file=f)
    except OSError:
        pass


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if DEV.type == "cuda":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # この画面が動いている間だけ、スリープさせない
        for _ in range(4):  # 必要なのは最大で約4.1GB。足りなければ少し待ち、それでも足りなければ遅くなるのを承知で進む
            free = torch.cuda.mem_get_info()[0] / 2**30
            say(f"GPUメモリの空き {free:.1f}GB")
            if free >= 4.4:
                break
            say("少し足りません。Glimmer やゲームを閉じてください。30秒後にもう一度見ます。")
            time.sleep(30)
    say(f"計算に使うもの: {torch.cuda.get_device_name() if DEV.type == 'cuda' else 'CPU'}", flush=True)
    A, T8 = Gguf(OLD), Gguf(Q8)
    z = np.load(DATA)
    cal, val, ev, held, keep = z["calib"], z["val"], z["ev"], z["held"], z["keep"]
    if TEST:
        cal, val, ev, held = cal[:12], val[:4], ev[[0, 7]], held[:0]
    nc, nv, ne = len(cal), len(cal) + len(val), len(ev) + len(held)
    ids = np.concatenate([cal, val, ev, held] if len(held) else [cal, val, ev])
    nd = len(ids)
    # 単語の埋め込み: 今のモデルの表 (V110にない単語は Q8_0 から)
    pos = np.full(1 << 18, -1, np.int64)
    d, t, _ = A.t["token_embd.weight"]
    pos[keep if d[1] == len(keep) else np.arange(d[1])] = np.arange(d[1])
    uni, inv = np.unique(ids, return_inverse=True)

    def table(g, idx):
        d, t, o = g.t["token_embd.weight"]
        rb = d[0] // TYPES[t][1] * TYPES[t][2]
        return torch.cat([decode(g.raw("token_embd.weight", int(i) * rb, rb), [d[0], 1], t).float() for i in idx]).cpu()
    e8 = table(T8, uni)
    eq = e8.clone()
    have = pos[uni] >= 0
    eq[torch.from_numpy(have)] = table(A, pos[uni][have])
    inv = torch.from_numpy(inv.reshape(-1))
    h8 = rms(e8)[inv].view(nd, TN, E).to(BF)
    hq = rms(eq)[inv].view(nd, TN, E).to(BF)
    ho, hs = hq[nv:].clone(), hq[nv:].clone()  # ho: 今の最速版、hs: 今の20tok/s版
    # 20tok/s版でも、質問 (まとめて読む部分) は全部の部品を計算する。True = 効いている部品だけの計算
    rg = np.random.default_rng(3)
    first = np.concatenate([rg.integers(0, TN // 2, nv), z["evp"][:len(ev)], np.full(len(held), 32)])
    part = torch.from_numpy(np.arange(TN)[None] >= first[:, None])
    sp = Sparse(SPARSE)
    say(f"文章 {nc}本で選び直し、{len(val)}本で確認、別の{ne}本で最後に採点", flush=True)
    NORM = ("attn_norm", "attn_q_norm", "attn_k_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")
    t_all = time.time()

    def new(nm, w8, mom, fq, f8):
        """1つの重みを選び直す。確認用の文章で良くならなければ元のまま。w8 は [行列] で受け取り、使い終わったら手放す"""
        d, t, _ = A.t[nm]
        f = OUT / nm
        old = A.raw(nm)
        if f.exists() and f.stat().st_size == len(old):
            return decode(np.fromfile(f, np.uint8), d, t)
        if t != 16 or mom is None:
            return decode(old, d, t)
        t0 = time.time()
        R = min(d[1], TEST) if TEST else d[1]
        ck = Check(fq, f8, w8, nc, nv)
        q = Codes(old[:len(old) // d[1] * R], R, d[0])
        e0 = ck(q.full())
        H, B = mom(w8)
        w = w8[:R].float()
        first_ = q.copy()
        a = tune(w, q, H, B[:R].mul_(KAPPA), 5)
        w1 = q.full()
        e1 = ck(w1)
        if e1 >= e0:  # めったにないが、差の補正なしでやり直す
            del w1
            q.restore(first_)
            tune(w, q, H, None, 4)
            w1 = q.full()
            e1 = ck(w1)
        del H, B, w
        mem = f"、GPUメモリ最大 {torch.cuda.max_memory_allocated() / 2**30:.1f}GB" if DEV.type == "cuda" else ""
        say(f"  {nm:26s} ずれ {e0:.4f} → {e1:.4f}  ({time.time() - t0:.0f}秒{mem})", flush=True)
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        if TEST:
            print("   目的の値", [round(v / a[0], 3) for v in a])
            x = decode(np.frombuffer(q.bytes(), np.uint8).copy(), [d[0], R], t)
            print("   書き出しの確認", float((x.float() - w1.float()).abs().max()))
            return decode(old, d, t)
        if e1 >= e0:
            return decode(old, d, t)
        with open(str(f) + ".part", "wb") as o:
            o.write(q.bytes())
        os.replace(str(f) + ".part", f)
        return w1

    for l in range(int(os.environ.get("RETUNE_TEST_LAYERS", 1)) if TEST else LAYERS):
        t0 = time.time()
        n_ = lambda x: f"blk.{l}.{x}.weight"
        norm = {x: decode(A.raw(n_(x)), *A.t[n_(x)][:2]) for x in NORM}
        r8 = lambda x: decode(T8.raw(n_(x)), *T8.t[n_(x)][:2])
        need = lambda xs: any(A.t[n_(x)][1] == 16 and not (OUT / n_(x)).exists() for x in xs)
        # 注意
        a8 = {x: r8(x).to(BF) for x in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output")}
        ao = {x: decode(A.raw(n_(x)), *A.t[n_(x)][:2]) for x in a8}
        inq = lambda i, j: rms(hq[i:j].to(DEV)) * norm["attn_norm"]
        in8 = lambda i, j: rms(h8[i:j].to(DEV)) * norm["attn_norm"]
        H = M = None
        if need(("attn_q", "attn_k", "attn_v", "attn_gate")):
            H, M = moments(inq, in8, nc, E, .03, .02)
        mom = None if H is None else (lambda w8: (H, w8.float() @ M))
        aq = {x: new(n_(x), a8[x], mom, inq, in8) for x in ("attn_q", "attn_k", "attn_v", "attn_gate")}
        H = M = mom = None
        gq, g8 = {**norm, **aq}, {**norm, **a8}
        hdq = lambda i, j: heads(inq(i, j), gq)
        hd8 = lambda i, j: heads(in8(i, j), g8)
        if need(("attn_output",)):
            H, M = moments(hdq, hd8, nc, 4096, .03, .02)
        mom = None if H is None else (lambda w8: (H, w8.float() @ M))
        aq["attn_output"] = new(n_("attn_output"), a8["attn_output"], mom, hdq, hd8)
        H = M = mom = None
        for h, g, w in ((hq, gq, aq["attn_output"]), (h8, g8, g8["attn_output"]), (ho, {**norm, **ao}, ao["attn_output"]), (hs, {**norm, **ao}, ao["attn_output"])):
            for i in range(0, len(h), BS):
                x = h[i:i + BS].to(DEV).float()
                h[i:i + BS] = (x + rms(lin(heads(rms(x) * norm["attn_norm"], g), w), 1e-8) * norm["post_attention_norm"]).to(BF).to(h.device)
        del a8, ao, aq, gq, g8
        # FFN
        inq = lambda i, j: rms(hq[i:j].to(DEV)) * norm["ffn_norm"]
        in8 = lambda i, j: rms(h8[i:j].to(DEV)) * norm["ffn_norm"]
        if need(("ffn_gate", "ffn_up")):
            H, M = moments(inq, in8, nc, E, .03, .02)
        mom = None if H is None else (lambda w8: (H, w8.float() @ M))
        fq, f8 = {}, {}
        for x in ("ffn_gate", "ffn_up"):
            f8[x] = r8(x).to(BF)
            fq[x] = new(n_(x), f8[x], mom, inq, in8)
        H = M = mom = None
        f8["ffn_down"] = r8("ffn_down").to(BF)
        miq = lambda i, j: mid(inq(i, j), fq)
        mi8 = lambda i, j: mid(in8(i, j), f8)

        def mom_down(w8):
            H, B = moments_down(miq, mi8, w8, nc, NF, .1, .02)
            for g in (fq, f8):  # 選び直している間は GPU から下ろす
                for x in ("ffn_gate", "ffn_up"):
                    g[x] = g[x].cpu()
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
            return H, B
        fq["ffn_down"] = new(n_("ffn_down"), f8["ffn_down"], mom_down if need(("ffn_down",)) else None, miq, mi8)
        for g in (fq, f8):
            for x in g:
                g[x] = g[x].to(DEV)

        def step(h, g, z=None, mask=None):
            for i in range(0, len(h), BS // 2):
                x = h[i:i + BS // 2].to(DEV).float()
                y = rms(x) * norm["ffn_norm"]
                o = lin(mid(y, g), g["ffn_down"])
                if z is not None:
                    o = torch.where(mask[i:i + BS // 2, :, None].to(DEV), Sparse.run(z, y, g["ffn_gate"]), o)
                h[i:i + BS // 2] = (x + rms(o, 1e-8) * norm["post_ffw_norm"]).to(BF).to(h.device)
        step(h8, f8); del f8
        fo = {x: decode(A.raw(n_(x)), *A.t[n_(x)][:2]) for x in ("ffn_gate", "ffn_up", "ffn_down")}
        z_ = sp.load(l) if l in sp.l else None
        step(hq, fq, z_, part); step(ho, fo); step(hs, fo, z_, part[nv:])
        del fq, fo, z_
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        far = lambda h: float(((h.float() - h8[nv:].float()) ** 2).sum() / (h8[nv:].float() ** 2).sum())
        left = (time.time() - t_all) / (l + 1) * (LAYERS - 1 - l) / 60
        say(f"{l + 1}/{LAYERS} 層  ここまでのずれ: 最速版 {far(ho):.4f} / 20tok/s版 {far(hs):.4f} / 選び直し {far(hq[nv:]):.4f}   {time.time() - t0:.0f}秒 (あと約{left:.0f}分)", flush=True)
    if TEST:
        return
    # 採点
    on = decode(A.raw("output_norm.weight"), *A.t["output_norm.weight"][:2])
    d, t, _ = T8.t["output.weight"]
    rb = d[0] // 32 * 34
    O = torch.empty((len(keep), E), dtype=BF, device=DEV)
    raw = T8.raw("output.weight").reshape(d[1], rb)
    for i in range(0, len(keep), 8192):
        k = keep[i:i + 8192]
        O[i:i + 8192] = decode(raw[k].reshape(-1).copy(), [d[0], len(k)], 8).to(BF)
    del raw
    kp = np.full(1 << 18, -1, np.int64); kp[keep] = np.arange(len(keep))
    res = []
    jp = list(z["evj"]) + [1] * 7 + [0] * (len(held) - 7)
    for s in range(ne):
        a = int(z["evp"][s]) if s < len(ev) else 32
        lo = lambda h: F.log_softmax((CAP * torch.tanh(lin(rms(h[s, a - 1:TN - 1].to(DEV)) * on, O) * SCALE / CAP)).float(), -1)
        b = lo(h8[nv:])
        row = [int(jp[s]), int(s < len(ev))]
        for h in (ho, hs, hq[nv:]):
            q = lo(h)
            row += [float((b.exp() * (b - q)).sum(-1).mean()), float((q.argmax(-1) == b.argmax(-1)).float().mean())]
        res.append(row)
    r = np.array(res)
    out = {}
    for nm, m in (("日本語", r[:, 0] == 1), ("英語・コード", r[:, 0] == 0), ("日本語 (前と同じ6本)", (r[:, 0] == 1) & (r[:, 1] == 1)), ("英語・コード (前と同じ3本)", (r[:, 0] == 0) & (r[:, 1] == 1))):
        m = r[m].mean(0)
        out[nm] = [float(v) for v in m[2:]]
        say(f"{nm}\n    最速版 ずれ {m[2]:.4f} 一致 {100 * m[3]:.1f}% / 20tok/s版 ずれ {m[4]:.4f} 一致 {100 * m[5]:.1f}% / 選び直し+20tok/s ずれ {m[6]:.4f} 一致 {100 * m[7]:.1f}%", flush=True)
    (OUT / "score.json").write_text(json.dumps({"summary": out, "rows": res}, ensure_ascii=False), encoding="utf-8")
    # 組み立て: 今のモデルを写して、選び直した重みだけ差しかえる
    say("新しいモデルを組み立てています…", flush=True)
    tmp = str(NEW) + ".part"
    shutil.copyfile(OLD, tmp)
    n = 0
    with open(tmp, "r+b") as o:
        for nm in A.t:
            f = OUT / nm
            if f.exists() and f.stat().st_size == A.size(nm):
                o.seek(A.base + A.t[nm][2]); o.write(f.read_bytes()); n += 1
    os.replace(tmp, NEW)
    say(f"できました: {NEW} ({n}個の重みを差しかえ、合計 {(time.time() - t_all) / 60:.0f}分)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n止めました。もう一度起動すると続きから始まります。")
    except Exception:
        import traceback
        say(traceback.format_exc())
