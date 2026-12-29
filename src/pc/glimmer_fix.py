#!/usr/bin/env python3
"""重みの直し方を何通りも試して、「最後の答えのずれ」で順位をつける。
V120 の失敗 (重み1つずつの誤差は減ったのに、答えは悪くなった) を受けて、採点は必ず最後の答えで行う。
試すのは 41〜51層だけ。良かった直し方は、あとで全部の層に広げる。
読むだけ: V110 (最速版のモデル) と D: の Q8_0、llama-20 の補助ファイル。書くのは glimmer/fix/ と loop/fix-result.json だけ。
途中で止めても、終わったぶんは残り、次に起動すると続きから始まる。
全画面のゲームが始まったら終了番号4で終わり (GPU のメモリを空ける)、glimmer-fix.bat がゲームの終わりを待って、続きから始める。
"""
import ctypes, json, os, shutil, struct, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import glimmer_rest as rest

ROOT = Path(os.environ.get("RETUNE_ROOT", r"C:\MuseWorkspace"))
G = ROOT / "glimmer"
OLD = Path(os.environ.get("RETUNE_OLD", str(Path(r"D:\MuseWorkspace\glimmer-old\to-hdd-1229\glimmer\Muse-Glimmer-1.5-30B-MIX-V110.gguf"))))
Q8 = Path(os.environ.get("RETUNE_Q8", r"D:\MuseWorkspace\glimmer-src\Muse-Glimmer-1.5-30B-Q8_0.gguf"))
IQ3 = Path(os.environ.get("FIX_IQ3", r"D:\MuseWorkspace\glimmer-old\Muse-Glimmer-1.5-30B-IQ3_XXS.gguf"))
DLL = os.environ.get("RETUNE_DLL", str(G / "llama-fast" / "ggml-base.dll"))
DATA = Path(os.environ.get("RETUNE_DATA", str(ROOT / "loop" / "retune-data.npz")))
SPARSE = Path(os.environ.get("RETUNE_SPARSE", str(G / "llama-20" / "muse-ffn.bin")))
OUT = Path(os.environ.get("RETUNE_OUT", str(G / "fix")))
RES = Path(os.environ.get("FIX_RES", str(ROOT / "loop" / "fix-result.json")))
TEST = int(os.environ.get("FIX_TEST", "0"))  # 動作確認用: 文章の長さをこの数に減らす
LAYERS, E, NF, TN = 52, 6656, 19968, TEST or 448
L0 = int(os.environ.get("FIX_L0", "41"))  # この層から後ろで試す
L_BEGIN = int(os.environ.get("FIX_BEGIN", "0"))  # 動作確認用: 流し始める層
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


def damp(H, alpha, lam):
    d = H.diagonal().clone()
    H *= 1 - alpha
    H.diagonal().copy_(d + lam * d.mean())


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


def put(f, text):  # 途中で止められても、こわれたファイルが残らないように書く
    t = Path(str(f) + ".part")
    t.write_text(text, encoding="utf-8")
    os.replace(t, f)


def leave(why):  # 見張りから呼ばれる。ファイルはどれも書き終えてから置きかえるので、いつ終わってもよい
    say("\n止める指示が来たので、終わります。" if why == "stop" else f"\nゲーム ({why}) が始まったので、いったん終わって GPU を空けます。")
    os._exit(3 if why == "stop" else 4)


def say(*a, **k):  # 画面と記録の両方に書く
    k.pop("flush", None)
    print(*a, flush=True, **k)
    try:
        with open(OUT / "log.txt", "a", encoding="utf-8") as f:
            print(time.strftime("%H:%M:%S"), *a, file=f)
    except OSError:
        pass


# ===== 直し方くらべ =====
AT = ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output")
FF = ("ffn_gate", "ffn_up", "ffn_down")
NORM = ("attn_norm", "attn_q_norm", "attn_k_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")
MIX = {"平方根": .5, "4分の1乗": .25, "8分の1乗": .125}  # 誤差の採点を、大きな成分にどのくらい偏らせるか (1 = V120 と同じ)
CUDA = DEV.type == "cuda"
EPOCHS = int(os.environ.get("FIX_EPOCHS", "5"))
LR = float(os.environ.get("FIX_LR", "2e-3"))


def free():
    if CUDA:
        torch.cuda.empty_cache()


def vram():
    return f"GPUメモリ最大 {torch.cuda.max_memory_allocated() / 2**30:.1f}GB" if CUDA else ""


def sign_table():  # 格子256 × 符号128。1回引くだけで8個の重みが出る
    bit = (torch.arange(128, device=DEV)[:, None] >> torch.arange(7, device=DEV)) & 1
    neg = torch.cat((bit, bit.sum(-1, keepdim=True) & 1), -1).bool()
    return torch.where(neg[:, None], -GRID[None], GRID[None]).reshape(-1, 8).to(BF)


TAB = sign_table()


def disk(name, make):
    """大きな配列はファイルに置き、必要なところだけ読む (PC のメモリを使いすぎないように)"""
    f = OUT / "cache" / name
    if not f.exists():
        f.parent.mkdir(exist_ok=True)
        with open(str(f) + ".part", "wb") as o:
            for a in make():
                o.write(memoryview(np.ascontiguousarray(a)).cast("B"))
        os.replace(str(f) + ".part", f)
    return np.memmap(f, np.uint8, "c")


class Mat:
    """1つの重み。中身はファイルに置き、使うときだけ GPU に広げる。
    IQ2_XXS はもとの形のまま、ほかの形式は 8bit の整数と16個ごとの倍率に直して置く (誤差は 0.01% 以下)"""

    def __init__(self, name, raw, d, t):  # raw: 中身、またはファイルの場所
        self.d, self.t = d, t
        if t == 16:
            self.b = np.memmap(raw, np.uint8, "c") if isinstance(raw, Path) else disk(name, lambda: [raw])
            return

        def make():
            w = decode(raw, d, t).view(d[1], -1, 16)
            q, k = [], []
            for i in range(0, d[1], 2048):
                v = w[i:i + 2048].float()
                a = v.abs().amax(-1).clamp_min(1e-30) / 127
                q.append((v / a[..., None]).round().to(torch.int8).cpu().numpy()); k.append(a.cpu().numpy())
            return q + k
        self.b = disk(name, make)

    def get(self, sd=None):  # sd: 256個ごとの倍率 (対数)
        C, R = self.d[:2]
        B = C // 256
        k2 = None if sd is None else torch.exp(sd)[:, :, None]
        if self.t == 16:
            b = torch.from_numpy(self.b).to(DEV).view(R, B, 66)
            v = b[:, :, 2:].contiguous().view(R, B, 8, 8)
            u = v[..., 4:].contiguous().view(torch.int32)
            idx = torch.cat([(u >> 7 * l) & 127 for l in range(4)], -1).mul_(256).add_(v[..., :4])
            k = b[:, :, :2].contiguous().view(torch.float16).float() * (2 * ((u[..., 0] >> 28) & 15) + 1)
            del b, v, u
            w = F.embedding(idx, TAB)
            w *= (k if k2 is None else k * k2).to(BF)[..., None, None]
        else:
            n = R * C
            w = torch.from_numpy(self.b[:n].view(np.int8)).to(DEV).to(BF).view(R, B, 16, 16)
            k = torch.from_numpy(self.b[n:].view(np.float32)).to(DEV).view(R, B, 16)
            w *= (k if k2 is None else k * k2).to(BF)[..., None]
        return w.view(R, C)


class LinD(torch.autograd.Function):
    """掛け算。後ろ向きのときに、256個ごとの倍率の傾きも出す"""

    @staticmethod
    def forward(ctx, x, w, sd):
        ctx.x, ctx.w = x.detach(), w
        return F.linear(x.to(BF), w).float()

    @staticmethod
    def backward(ctx, g):
        w, x, gf = ctx.w, ctx.x.reshape(-1, ctx.x.shape[-1]).to(BF), g.reshape(-1, g.shape[-1])
        gx = (gf.to(BF) @ w).float().view(ctx.x.shape)
        gd = torch.stack([(F.linear(x[:, c:c + 256], w[:, c:c + 256]).float() * gf).sum(0) for c in range(0, w.shape[1], 256)], 1)
        return gx, None, gd


def ops(g, w, p):
    N = (lambda n: g[n]) if p is None else (lambda n: g[n] * torch.exp(p[n]))

    def M(n, y):
        if p is None:
            return lin(y, w[n])
        o = LinD.apply(y, w[n], p["d_" + n]) if "d_" + n in p else lin(y, w[n])
        return o * torch.exp(p["s_" + n])
    return N, M


def att(x, g, w, p=None):
    B, (N, M) = x.shape[0], ops(g, w, p)
    X = rms(x) * N("attn_norm")
    q = rope(rms(M("attn_q", X).view(B, TN, 32, 128).transpose(1, 2)) * N("attn_q_norm"))
    k = rope(rms(M("attn_k", X).view(B, TN, 2, 128).transpose(1, 2)) * N("attn_k_norm"))
    v = M("attn_v", X).view(B, TN, 2, 128).transpose(1, 2)
    o = F.scaled_dot_product_attention(q, k.repeat_interleave(16, 1), v.repeat_interleave(16, 1), is_causal=True)
    o = o.transpose(1, 2).reshape(B, TN, 4096) * torch.sigmoid(M("attn_gate", X))
    return x + rms(M("attn_output", o), 1e-8) * N("post_attention_norm")


def ffn(x, g, w, p=None):
    N, M = ops(g, w, p)
    y = rms(x) * N("ffn_norm")
    return x + rms(M("ffn_down", F.silu(M("ffn_gate", y)) * M("ffn_up", y)), 1e-8) * N("post_ffw_norm")


def logp(z):
    return F.log_softmax(CAP * torch.tanh(z * SCALE / CAP), -1)


def flows(A, T8, ids, part, keep):
    """文章を流す。元のモデルは最後まで、20tok/s版は L0 層目の手前まで"""
    f = OUT / "flow.pt"
    st = torch.load(f, mmap=True) if f.exists() else None
    if st and st["l"] < LAYERS:
        st = {k: v.clone() if torch.is_tensor(v) else v for k, v in st.items()}
    if st and st["l"] == LAYERS:
        st = torch.load(f, mmap=True)
        return st["s"], st["t"]
    if st is None:
        pos = np.full(1 << 18, -1, np.int64)
        d = A.t["token_embd.weight"][0]
        pos[keep if d[1] == len(keep) else np.arange(d[1])] = np.arange(d[1])
        uni, inv = np.unique(ids, return_inverse=True)

        def table(g, idx):
            d, t, _ = g.t["token_embd.weight"]
            rb = d[0] // TYPES[t][1] * TYPES[t][2]
            return torch.cat([decode(g.raw("token_embd.weight", int(i) * rb, rb), [d[0], 1], t).float() for i in idx]).cpu()
        e8 = table(T8, uni)
        eq = e8.clone()
        have = pos[uni] >= 0
        eq[torch.from_numpy(have)] = table(A, pos[uni][have])
        inv = torch.from_numpy(inv.reshape(-1))
        st = dict(l=L_BEGIN, t=rms(e8)[inv].view(len(ids), TN, E).to(BF), s=rms(eq)[inv].view(len(ids), TN, E).to(BF))
    sp = Sparse(SPARSE)
    t_all, l_first = time.time(), st["l"]
    for l in range(l_first, LAYERS):
        n_ = lambda x: f"blk.{l}.{x}.weight"
        g = {x: decode(A.raw(n_(x)), *A.t[n_(x)][:2]) for x in NORM}
        for key, src in (("t", T8), ("s", A)):
            if key == "s" and l >= L0:
                continue
            h = st[key]
            w = {x: decode(src.raw(n_(x)), *src.t[n_(x)][:2]).to(BF) for x in AT}
            for i in range(0, len(h), 8):
                h[i:i + 8] = att(h[i:i + 8].to(DEV).float(), g, w).to(BF).to(h.device)
            w = {x: decode(src.raw(n_(x)), *src.t[n_(x)][:2]).to(BF) for x in FF}
            z = sp.load(l) if key == "s" and l in sp.l else None
            for i in range(0, len(h), 4):
                x = h[i:i + 4].to(DEV).float()
                if z is None:
                    y = ffn(x, g, w)
                else:
                    y = rms(x) * g["ffn_norm"]
                    o = torch.where(part[i:i + 4, :, None].to(DEV), Sparse.run(z, y, w["ffn_gate"]), lin(mid(y, w), w["ffn_down"]))
                    y = x + rms(o, 1e-8) * g["post_ffw_norm"]
                h[i:i + 4] = y.to(BF).to(h.device)
            del w, z
            free()
        st["l"] = l + 1
        if l % 10 == 9 or l == LAYERS - 1:
            torch.save({k: v.clone() if torch.is_tensor(v) else v for k, v in st.items()}, str(f) + ".part"); os.replace(str(f) + ".part", f)
        n = l + 1 - l_first
        say(f"準備 {l + 1}/{LAYERS} 層 (あと約{(time.time() - t_all) / n * (LAYERS - l - 1) / 60:.0f}分)")
    del st, h
    st = torch.load(f, mmap=True)
    return st["s"], st["t"]


class Tail:
    """L0 層目から最後まで"""

    def __init__(self, A, T8, keep):
        self.A = A
        self.g = {l: {x: decode(A.raw(f"blk.{l}.{x}.weight"), *A.t[f"blk.{l}.{x}.weight"][:2]) for x in NORM} for l in range(L0, LAYERS)}
        self.m = {}
        for l in range(L0, LAYERS):
            for x in AT + FF:
                nm = f"blk.{l}.{x}.weight"
                self.m[l, x] = Mat(nm, A.raw(nm), *A.t[nm][:2])
        self.on = decode(A.raw("output_norm.weight"), *A.t["output_norm.weight"][:2])
        d, _, at = T8.t["output.weight"]
        rb = d[0] // 32 * 34

        def rows():  # 出力の表 (Q8_0) から、使う単語の行だけ
            for i in range(0, d[1], 16384):
                n = min(16384, d[1] - i)
                k = keep[(keep >= i) & (keep < i + n)] - i
                yield T8.raw("output.weight", i * rb, n * rb).reshape(n, rb)[k]
        assert (np.diff(keep) > 0).all()
        self.no = len(keep)
        self.o = disk("output", rows)

    def O(self, idx=None):
        """出力の表を GPU に広げる。idx があれば、その行だけ"""
        b = self.o.reshape(self.no, -1)
        n = self.no if idx is None else len(idx)
        w = torch.empty((n, E), dtype=BF, device=DEV)
        for i in range(0, n, 8192):
            c = torch.from_numpy(np.array(b[i:i + 8192] if idx is None else b[idx[i:i + 8192]])).to(DEV).view(-1, E // 32, 34)
            w[i:i + 8192] = (c[:, :, 2:].contiguous().view(torch.int8).float() * c[:, :, :2].contiguous().view(torch.float16).float()).view(-1, E).to(BF)
        return w

    def w(self, l, names, ch, P):
        return {n: ch.get((l, n), self.m[l, n]).get(P[l].get("d_" + n) if P else None) for n in names}

    def run(self, X, ch, P, l0=L0, half=0):
        """X (GPU, bf16) を最後の層まで進める。half=1 なら l0 層目の FFN から"""
        for l in range(l0, LAYERS):
            p = P[l] if P else None
            for names, fn, bs in ((AT, att, 8), (FF, ffn, 4)):
                if l == l0 and half and fn is att:
                    continue
                w = self.w(l, names, ch, P)
                for i in range(0, len(X), bs):
                    X[i:i + bs] = fn(X[i:i + bs].float(), self.g[l], w, p).to(BF)
                del w
        return X

    def score(self, X, T, first, P):
        """文章ごとの、元のモデルとのずれと一致"""
        O = self.O()
        on = self.on * torch.exp(P["on"]["on"]) if P else self.on
        r = []
        for i in range(len(X)):
            a = int(first[i])
            b = logp(lin(rms(T[i, a - 1:TN - 1].to(DEV)) * self.on, O))
            q = logp(lin(rms(X[i, a - 1:TN - 1]) * on, O))
            r.append([float((b.exp() * (b - q)).sum(-1).mean()), float((q.argmax(-1) == b.argmax(-1)).float().mean())])
        del O
        free()
        return np.array(r)


def eig(H):
    try:
        e, V = torch.linalg.eigh(H)
    except Exception:
        free()
        e, V = (x.to(DEV) for x in torch.linalg.eigh(H.cpu()))
    return e.clamp_min(0) / e.mean(), V


def retune(tail, T8, S, tr):
    """採点の重みづけを変えて、IQ2_XXS の重みを選び直す (容量も速さも同じ)"""
    A = tail.A
    todo = {(l, x): [m for m in MIX if not (OUT / m / f"blk.{l}.{x}.weight").exists()]
            for l in range(L0, LAYERS) for x in ("attn_q", "attn_k", "attn_gate", "ffn_gate", "ffn_up") if A.t[f"blk.{l}.{x}.weight"][1] == 16}
    if any(todo.values()):
        for m in MIX:
            (OUT / m).mkdir(exist_ok=True)
        X = S[tr].clone()
        t0, total, done = time.time(), sum(map(len, todo.values())), 0
        for l in range(L0, LAYERS):
            g = tail.g[l]
            for names, fn, nrm in ((AT, att, "attn_norm"), (FF, ffn, "ffn_norm")):
                part = [x for x in names if todo.get((l, x))]
                if part:
                    H = torch.zeros((E, E), device=DEV); n = 0
                    for i in range(0, len(X), 8):
                        y = (rms(X[i:i + 8].to(DEV)) * g[nrm])[:, 4:].reshape(-1, E)
                        H.addmm_(y.T, y); n += len(y)
                    ev, V = eig(H / n)
                    del H
                    for m, gam in MIX.items():
                        Hm = None
                        for x in part:
                            if m not in todo[l, x]:
                                continue
                            nm = f"blk.{l}.{x}.weight"
                            d, t, _ = A.t[nm]
                            if Hm is None:
                                k = ev.clamp_min(1e-6) ** gam
                                Hm = (V * (k + .02 * k.mean())) @ V.T
                            q = Codes(A.raw(nm), d[1], d[0])
                            w8 = decode(T8.raw(nm), *T8.t[nm][:2]).float()
                            tune(w8, q, Hm, None, 4)
                            del w8
                            f = OUT / m / nm
                            with open(str(f) + ".part", "wb") as o:
                                o.write(q.bytes())
                            os.replace(str(f) + ".part", f)
                            done += 1
                            free()
                    del ev, V, Hm
                    say(f"選び直し {l}層 {'注意' if fn is att else 'FFN'} ({done}/{total}、あと約{(time.time() - t0) / done * (total - done) / 60:.0f}分、{vram()})")
                w = tail.w(l, names, {}, None)
                for i in range(0, len(X), 4):
                    X[i:i + 4] = fn(X[i:i + 4].to(DEV).float(), g, w).to(BF).to(X.device)
                del w
                free()
    return {m: {(l, x): Mat("", OUT / m / f"blk.{l}.{x}.weight", *A.t[f"blk.{l}.{x}.weight"][:2]) for l, x in todo} for m in MIX}


def graft(tail, layers):
    """最初の3bit版 (IQ3_XXS) から、後ろの層のゲートと up だけを移植する。そのぶん容量が増える"""
    g, ch, add = Gguf(IQ3), {}, 0
    for l in layers:
        for x in ("ffn_gate", "ffn_up"):
            nm = f"blk.{l}.{x}.weight"
            if g.size(nm) > tail.A.size(nm):
                ch[l, x] = Mat("iq3-" + nm, g.raw(nm), *g.t[nm][:2])
                add += g.size(nm) - tail.A.size(nm)
    return ch, add / 2**20


def pick(tail, sets, S, T, first, ch_docs):
    """重みを1組ずつ、最後の答えが一番良くなるものに決めていく"""
    f = OUT / "pick.json"
    X, Tc, fc = S[ch_docs].to(DEV), T[ch_docs], first[ch_docs]
    plan = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    ch = {}
    best = tail.score(tail.run(X.clone(), ch, None), Tc, fc, None)[:, 0].mean()
    say(f"1組ずつ選ぶ: はじめのずれ {best:.4f}")
    for l in range(L0, LAYERS):
        for half, names in enumerate((AT, FF)):
            keys = [(l, x) for x in names if (l, x) in next(iter(sets.values()))]
            if keys:
                tag = f"{l}{'注意' if not half else 'FFN'}"
                if tag not in plan:
                    r = {}
                    for m, c in sets.items():
                        r[m] = float(tail.score(tail.run(X.clone(), {**ch, **{k: c[k] for k in keys}}, None, l, half), Tc, fc, None)[:, 0].mean())
                    m = min(r, key=r.get)
                    plan[tag] = m if r[m] < best else ""
                    best = min(best, r[m])
                    put(f, json.dumps(plan, ensure_ascii=False))
                    say(f"  {l}層 {'FFN' if half else '注意'}: {plan[tag] or 'もとのまま'}  ずれ {best:.4f}")
                if plan[tag]:
                    ch.update({k: sets[plan[tag]][k] for k in keys})
            w = tail.w(l, names, ch, None)
            fn, bs = (ffn, 4) if half else (att, 8)
            for i in range(0, len(X), bs):
                X[i:i + bs] = fn(X[i:i + bs].float(), tail.g[l], w).to(BF)
            del w
    return ch


def train(tag, tail, ch, fine, S, T, first, tr, ch_docs, vs):
    """重みの中身は変えず、倍率だけを「最後の答えのずれ」が小さくなるように学習する。fine なら256個ごとの倍率も"""
    f = OUT / (tag + ".pt")
    ck = torch.load(f, map_location=DEV) if f.exists() else None
    if ck and ck["done"]:
        return ck["best"]
    L = range(L0, LAYERS)
    z = lambda *s: torch.zeros(s, device=DEV)
    if ck:
        P, m1, m2, st, ep0, best, bv = (ck[k] for k in ("P", "m1", "m2", "st", "ep", "best", "bv"))
    else:
        P = {l: {**{n: z(*tail.g[l][n].shape) for n in NORM}, **{"s_" + n: z(tail.m[l, n].d[1]) for n in AT + FF},
                 **({"d_" + n: z(tail.m[l, n].d[1], tail.m[l, n].d[0] // 256) for n in AT + FF} if fine else {})} for l in L}
        P["on"] = {"on": z(E)}
        m1 = {l: {n: torch.zeros_like(v) for n, v in P[l].items()} for l in P}
        m2 = {l: {n: torch.zeros_like(v) for n, v in P[l].items()} for l in P}
        st, ep0, best, bv = 0, 0, None, 9.
    bs = 4
    total = EPOCHS * (len(tr) // bs)
    Xc = S[ch_docs].to(DEV)
    for ep in range(ep0, EPOCHS):
        t0, ls = time.time(), []
        Os = tail.O(vs)
        order = np.random.default_rng(100 + ep).permutation(tr)
        for b0 in range(0, len(order) - bs + 1, bs):
            idx = order[b0:b0 + bs]
            x, keepx = S[idx].to(DEV).float(), []
            for l in L:  # 前向き
                w = tail.w(l, AT, ch, P); a = x.to(BF); x = att(x, tail.g[l], w, P[l])
                w = tail.w(l, FF, ch, P); keepx.append((a, x.to(BF))); x = ffn(x, tail.g[l], w, P[l])
                del w
            fi = torch.as_tensor(first[idx], device=DEV).clamp_min(min(32, TN // 2))
            pos = torch.arange(TN, device=DEV)[None]
            mk = (pos >= fi[:, None] - 1) & (pos < TN - 1)
            xs, ts, n = x[mk], T[idx].to(DEV)[mk], int(mk.sum())
            gz, go, lo = [], z(E), 0.
            for i in range(0, n, 256):
                with torch.enable_grad():
                    u, o = xs[i:i + 256].detach().requires_grad_(), P["on"]["on"].detach().requires_grad_()
                    t = logp(lin(rms(ts[i:i + 256]) * tail.on, Os)).detach()
                    q = logp(lin(rms(u) * (tail.on * torch.exp(o)), Os))
                    loss = (t.exp() * (t - q)).sum() / n
                    a, b = torch.autograd.grad(loss, (u, o))
                gz.append(a); go += b; lo += float(loss)
            gx = torch.zeros_like(x); gx[mk] = torch.cat(gz)
            G_ = {"on": {"on": go}}
            del x, xs, ts, gz
            for l in reversed(L):  # 後ろ向き
                a, b = keepx.pop(); G_[l] = {}
                for names, fn, x0, own in ((FF, ffn, b, ("ffn_norm", "post_ffw_norm")), (AT, att, a, NORM[:4])):
                    w = tail.w(l, names, ch, P)
                    ks = list(own) + ["s_" + n_ for n_ in names] + (["d_" + n_ for n_ in names] if fine else [])
                    with torch.enable_grad():
                        x1 = x0.float().requires_grad_()
                        p = {k: P[l][k].detach().requires_grad_() for k in ks}
                        gr = torch.autograd.grad(fn(x1, tail.g[l], w, p), [x1] + [p[k] for k in ks], gx)
                    gx = gr[0]
                    G_[l].update(zip(ks, gr[1:]))
                    del w, x1, p, gr
            st += 1; ls.append(lo)
            lr = LR * min(1., st / 8) * (.5 + .5 * np.cos(np.pi * st / (total + 1)))
            for l in P:
                for k in P[l]:
                    g = G_[l][k]
                    m1[l][k].mul_(.9).add_(g, alpha=.1); m2[l][k].mul_(.99).addcmul_(g, g, value=.01)
                    P[l][k].sub_(lr * (m1[l][k] / (1 - .9 ** st)) / ((m2[l][k] / (1 - .99 ** st)).sqrt() + 1e-12))
            if b0 == 0 and ep == ep0:
                say(f"{tag}: 1回目の計算 {time.time() - t0:.0f}秒、{vram()}")
        del Os
        free()
        v = tail.score(tail.run(Xc.clone(), ch, P), T[ch_docs], first[ch_docs], P)[:, 0].mean()
        if v < bv:
            bv, best = float(v), {l: {n: p.clone() for n, p in P[l].items()} for l in P}
        say(f"{tag}: {ep + 1}/{EPOCHS}周  学習中 {np.mean(ls):.4f}  選ぶ用の文章のずれ {v:.4f}  ({time.time() - t0:.0f}秒)")
        torch.save(dict(P=P, m1=m1, m2=m2, st=st, ep=ep + 1, best=best, bv=bv, done=ep + 1 == EPOCHS), str(f) + ".part")
        os.replace(str(f) + ".part", f)
    return best


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rest.clear()
    rest.watch(leave)
    if CUDA:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # この画面が動いている間だけ、スリープさせない
        for _ in range(4):
            mem = torch.cuda.mem_get_info()[0] / 2**30
            say(f"GPUメモリの空き {mem:.1f}GB")
            if mem >= 4.6:
                break
            say("少し足りません。Glimmer やゲームを閉じてください。30秒後にもう一度見ます。")
            time.sleep(30)
    say(f"計算に使うもの: {torch.cuda.get_device_name() if CUDA else 'CPU'}")
    t_all = time.time()
    A, T8 = Gguf(OLD), Gguf(Q8)
    z = np.load(DATA)
    cal, val, ev, held, keep = (z[k] for k in ("calib", "val", "ev", "held", "keep"))
    evp, evj, ntr = z["evp"], z["evj"], 152
    if TEST:
        cal, val, ev, held, evp, evj, ntr = cal[:6, :TN], val[:1, :TN], ev[[0, 7], :TN], held[:0, :TN], np.full(2, TN // 2), evj[[0, 7]], 4
    ids = np.concatenate([cal, val, ev, held])
    nd, ns = len(ids), len(cal) + len(val)
    tr, cd, te = np.arange(ntr), np.arange(ntr, ns), np.arange(ns, nd)
    first = np.concatenate([np.random.default_rng(3).integers(1, TN // 2, ns), evp, np.full(len(held), 32)]).clip(1)
    first[tr] = first[tr].clip(1); first[cd] = np.maximum(first[cd], min(32, TN // 2))
    part = torch.from_numpy(np.arange(TN)[None] >= first[:, None])
    jp = np.array(list(evj) + ([1] * 7 + [0] * (len(held) - 7) if len(held) else [])).astype(bool)
    say(f"文章 {len(tr)}本で直し、{len(cd)}本で選び、別の{len(te)}本で採点 ({L0}〜{LAYERS - 1}層だけ)")
    S, T = flows(A, T8, ids, part, keep)
    tail = Tail(A, T8, keep)
    R = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}

    def show():
        b = R["今の20 tok/s版"]
        say("\n=== ここまでの順位 (ずれが小さいほど、元のモデルに近い) ===")
        for k, v in sorted(R.items(), key=lambda a: a[1]["選ぶ用"]):
            j, e = v["日本語"], v["英語・コード"]
            say(f"  {k:<22s} 日本語 ずれ {j[0]:.4f} ({100 * (j[0] / b['日本語'][0] - 1):+.1f}%) 一致 {j[1]:.1f}% / 英語・コード ずれ {e[0]:.4f} ({100 * (e[0] / b['英語・コード'][0] - 1):+.1f}%) 一致 {e[1]:.1f}%")
        say("")

    def test(tag, ch, P):
        if tag not in R:
            r = tail.score(tail.run(S[np.concatenate([cd, te])].to(DEV), ch, P), T[np.concatenate([cd, te])], first[np.concatenate([cd, te])], P)
            c, r = r[:len(cd)], r[len(cd):]
            R[tag] = {"選ぶ用": float(c[:, 0].mean()), "日本語": [float(r[jp, 0].mean()), 100 * float(r[jp, 1].mean())], "英語・コード": [float(r[~jp, 0].mean()), 100 * float(r[~jp, 1].mean())], "文章ごと": r.tolist(), "分": round((time.time() - t_all) / 60, 1)}
            put(RES, json.dumps(R, ensure_ascii=False, indent=1))
        if len(R) > 1:
            show()
    test("今の20 tok/s版", {}, None)
    # 学習に使う単語: 文章に出た単語と、元のモデルが上位にした単語。足りないぶんは適当に足す
    f = OUT / "vocab.npy"
    if not f.exists():
        kp = np.full(1 << 18, -1, np.int64); kp[keep] = np.arange(len(keep))
        c = kp[np.unique(ids[tr])]
        c = [c[c >= 0]]
        O = tail.O()
        for i in tr:
            c.append(np.unique(lin(rms(T[i, ::3].to(DEV)) * tail.on, O).topk(16, -1)[1].cpu().numpy()))
        del O
        c = np.unique(np.concatenate(c))
        more = np.setdiff1d(np.arange(len(keep)), c)
        np.save(OUT / "vocab-part.npy", np.sort(np.concatenate([c, np.random.default_rng(5).choice(more, max(0, min(len(more), 40000 - len(c))), replace=False)])))
        os.replace(OUT / "vocab-part.npy", f)
    vs = np.load(f)
    a = dict(tail=tail, S=S, T=T, first=first, tr=tr, ch_docs=cd, vs=vs)
    P = train("倍率の学習", ch={}, fine=False, **a); test("倍率の学習", {}, P)
    if IQ3.exists():
        ls = range(L0, min(L0 + 7, LAYERS))
        ch, mb = graft(tail, ls)
        nm = f"3bit移植 {ls[0]}〜{ls[-1]}層 (+{mb:.0f}MB)"
        test(nm, ch, None)
        P = train("3bit移植＋倍率の学習", ch=ch, fine=False, **a); test("3bit移植＋倍率の学習", ch, P)
        del ch
    sets = retune(tail, T8, S, tr)
    for m in MIX:
        test(f"選び直し {m}", sets[m], None)
    ch = pick(tail, sets, S, T, first, cd); test("選び直し 1組ずつ選ぶ", ch, None)
    P = train("1組ずつ選ぶ＋倍率の学習", ch=ch, fine=False, **a); test("1組ずつ選ぶ＋倍率の学習", ch, P)
    P = train("1組ずつ選ぶ＋細かい倍率の学習", ch=ch, fine=True, **a); test("1組ずつ選ぶ＋細かい倍率の学習", ch, P)
    f = ROOT / "loop" / "after-fix.json"  # うまく終わったときだけ、試作モデルの組み立てと測定の指示を置く
    if f.exists():
        for n, j in json.loads(f.read_text(encoding="utf-8")).items():
            if not any((ROOT / "loop" / f"{k}-{n}.json").exists() for k in ("next", "job", "result")):
                (ROOT / "loop" / f"next-{n}.json").write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
    say(f"全部終わりました (合計 {(time.time() - t_all) / 60:.0f}分)。Claude に「おわった」と伝えてください。")
    say("このあと、一番良かった直し方で試作モデルを作って測り、最初の3bit版とも比べます (合わせて約1時間半、自動)。やめるときは、この画面を閉じてください。")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n止めました。もう一度起動すると続きから始まります。")
    except Exception:
        import traceback
        say(traceback.format_exc())
