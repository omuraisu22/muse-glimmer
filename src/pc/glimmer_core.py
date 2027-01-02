#!/usr/bin/env python3
"""Glimmer の計算の本体 (1層ずつ流す)。glimmer_tr.py などから使う。
llama.cpp の muse-glimmer.cpp と同じ計算にしてある。4層ごとの「広い注意」の層 (3, 7, …, 51) では、位置の回転をかけない。
読むだけ: V110、D: の Q8_0、20tok/s版の補助ファイル、loop/glimmer-data2.npz。書くのは glimmer/v2/ と loop/ の結果だけ。"""
import ctypes, json, os, struct, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import glimmer_rest as rest

env = os.environ.get
ROOT = Path(env("RETUNE_ROOT", r"C:\MuseWorkspace"))
G = ROOT / "glimmer"
OLD = Path(env("RETUNE_OLD", str(Path(r"D:\MuseWorkspace\glimmer-old\to-hdd-1229\glimmer\Muse-Glimmer-1.5-30B-MIX-V110.gguf"))))
Q8 = Path(env("RETUNE_Q8", r"D:\MuseWorkspace\glimmer-src\Muse-Glimmer-1.5-30B-Q8_0.gguf"))
DLL = env("RETUNE_DLL", str(G / "llama-fast" / "ggml-base.dll"))
DATA = Path(env("RETUNE_DATA", str(ROOT / "loop" / "glimmer-data2.npz")))
SPARSE = Path(env("TR_SPARSE") or env("RETUNE_SPARSE", str(G / "llama-20" / "muse-ffn.bin")))
OUT = Path(env("RETUNE_OUT", str(G / "v2")))
LAYERS, E, NF = int(env("V2_LAYERS", "52")), 6656, 19968
SCALE, CAP = 0.1961161345243454, 20.0
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CUDA = DEV.type == "cuda"
BF = torch.bfloat16
torch.set_grad_enabled(False)
TYPES = {0: ("f32", 1, 4), 8: ("q8_0", 32, 34), 10: ("q2_K", 256, 84), 11: ("q3_K", 256, 110), 12: ("q4_K", 256, 144), 13: ("q5_K", 256, 176), 14: ("q6_K", 256, 210), 16: ("iq2_xxs", 256, 66),
         17: ("iq2_xs", 256, 74), 18: ("iq3_xxs", 256, 98), 19: ("iq1_s", 256, 50), 21: ("iq3_s", 256, 110), 22: ("iq2_s", 256, 82), 23: ("iq4_xs", 256, 136), 29: ("iq1_m", 256, 56)}
AT = ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output")
FF = ("ffn_gate", "ffn_up", "ffn_down")
NORM = ("attn_norm", "attn_q_norm", "attn_k_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")
if os.name == "nt":
    os.add_dll_directory(str(Path(DLL).parent))
LIB = ctypes.CDLL(DLL)


# ---- 画面・記録・休み方
def say(*a):
    print(*a, flush=True)
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / "log.txt", "a", encoding="utf-8") as f:
            print(time.strftime("%H:%M:%S"), *a, file=f)
    except OSError:
        pass


def leave(why):  # 見張りから呼ばれる。ファイルはどれも書き終えてから置きかえるので、いつ終わってもよい
    say("\n止める指示が来たので、終わります。" if why == "stop" else f"\nゲーム ({why}) が始まったので、いったん終わって GPU を空けます。")
    os._exit(3 if why == "stop" else 4)


def put(f, text):
    t = Path(str(f) + ".part")
    t.write_text(text, encoding="utf-8")
    os.replace(t, f)


def save(x, f):
    torch.save(x, str(f) + ".part")
    os.replace(str(f) + ".part", f)


def free():
    if CUDA:
        torch.cuda.empty_cache()


def vram():
    return f"GPUメモリ最大 {torch.cuda.max_memory_allocated() / 2**30:.1f}GB" if CUDA else ""


def begin(need=4.6):
    OUT.mkdir(parents=True, exist_ok=True)
    rest.clear(); rest.watch(leave)
    if CUDA:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # 動いている間はスリープしない
        for _ in range(4):
            m = torch.cuda.mem_get_info()[0] / 2**30
            if m >= need:
                break
            say(f"GPUメモリの空きが {m:.1f}GB です。Glimmer やゲームを閉じてください。30秒後にもう一度見ます。"); time.sleep(30)


# ---- モデルのファイル
class Gguf:
    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def __init__(self, path):
        self.path = path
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
        k0 = self.p
        for _ in range(nk):
            skip(8); skip(u("I"))
        self.kv = (nk, bytes(b[k0:self.p]))  # 設定の部分 (そのまま写すときに使う)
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

    def w(self, nm):
        d, t, _ = self.t[nm]
        return decode(self.raw(nm), d, t)

    def rows(self, nm, idx):  # 表の決まった行だけ
        d, t, _ = self.t[nm]
        rb = d[0] // TYPES[t][1] * TYPES[t][2]
        return torch.cat([decode(self.raw(nm, int(i) * rb, rb), [d[0], 1], t).float() for i in idx])


def grid():  # IQ2_XXS の256個の形
    b = np.zeros(66, np.uint8)
    b[:2] = np.frombuffer(np.float16(1).tobytes(), np.uint8)
    o, g = np.empty(256, np.float32), np.empty((256, 8), np.float32)
    fn = LIB.dequantize_row_iq2_xxs
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    for i in range(0, 256, 4):
        b[2:6] = [i, i + 1, i + 2, i + 3]
        fn(b.ctypes.data, o.ctypes.data, 256)
        g[i:i + 4] = o[:32].reshape(4, 8)
    g = torch.from_numpy(g).to(DEV)
    bit = (torch.arange(128, device=DEV)[:, None] >> torch.arange(7, device=DEV)) & 1
    neg = torch.cat((bit, bit.sum(-1, keepdim=True) & 1), -1).bool()
    return torch.where(neg[:, None], -g[None], g[None]).reshape(-1, 8).to(BF)  # 符号128 × 形256


TAB = grid()


def decode(b, d, t):
    """量子化されたバイト列を GPU の bfloat16 (Q8_0 と F32 は float32) に戻す"""
    n = int(np.prod(d))
    shape = (d[1], d[0]) if len(d) > 1 else (d[0],)
    if t == 0:
        return torch.from_numpy(b.view(np.float32).copy()).to(DEV)
    if t == 8:
        o = torch.empty(shape, dtype=torch.float32, device=DEV)
        v, s = o.view(-1, 32), b.reshape(-1, 34)
        for i in range(0, len(s), 1 << 20):
            c = torch.from_numpy(s[i:i + (1 << 20)]).to(DEV)
            v[i:i + (1 << 20)] = c[:, :2].contiguous().view(torch.float16).float() * c[:, 2:].contiguous().view(torch.int8).float()
        return o
    if t == 16:
        o = torch.empty((n // 256, 256), dtype=BF, device=DEV)
        s = b.reshape(-1, 66)
        for i in range(0, len(s), 1 << 17):
            c = torch.from_numpy(s[i:i + (1 << 17)]).to(DEV)
            v = c[:, 2:].contiguous().view(-1, 8, 8)
            u = v[..., 4:].contiguous().view(torch.int32)[..., 0]
            idx = torch.stack([((u >> 7 * l) & 127) * 256 + v[..., l] for l in range(4)], -1)
            k = c[:, :2].contiguous().view(torch.float16).float() * (2 * ((u >> 28) & 15) + 1)
            o[i:i + (1 << 17)] = (F.embedding(idx, TAB) * k.to(BF)[..., None, None]).view(-1, 256)
        return o.view(shape)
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


# ---- 計算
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


def norms(A, l):  # 層ごとの倍率。"rope" は、位置の回転をかける層かどうか
    return {**{x: A.w(f"blk.{l}.{x}.weight") for x in NORM}, "rope": l % 4 != 3}


KVQ = [""]  # "4"・"5"・"6" なら、会話の記録 (k と v) をその bit で持ったときの計算にする。うしろに r を付けると、llama.cpp と同じく、回転してから丸める


def fwht(x, n):  # 最後の次元を n 個ずつ、アダマール変換 (2回かけると元に戻る)
    y = x.reshape(-1, n); k = 1
    while k < n:
        y = y.view(-1, n // k // 2, 2, k); y = torch.stack((y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]), 2).view(-1, n); k *= 2
    return (y / n ** .5).view(x.shape)


def kvq(x, n=128):  # ggml の q4_0・q5_0 と同じ丸め方 (32個ごと)。n: 回転の幅 (llama.cpp では k が 128、v が 64)
    if not KVQ[0]:
        return x
    if KVQ[0].endswith("r"):
        m = KVQ[0]; KVQ[0] = m[:-1]; x = fwht(kvq(fwht(x, n)), n); KVQ[0] = m; return x
    h = 2 ** (int(KVQ[0]) - 1); y = x.reshape(-1, 32); d = y.gather(1, y.abs().argmax(1, keepdim=True)) / -h
    return (((y / torch.where(d == 0, 1., d) + h + .5).floor().clamp(0, 2 * h - 1) - h) * d).view(x.shape)


def heads(X, g, w):  # 注意の出力をまとめる前 (attn_output の入力)。X は正規化ずみ
    B, T = X.shape[:2]
    R = rope if g["rope"] else (lambda v: v)
    q = R(rms(lin(X, w["attn_q"]).view(B, T, 32, 128).transpose(1, 2)) * g["attn_q_norm"])
    k = R(rms(lin(X, w["attn_k"]).view(B, T, 2, 128).transpose(1, 2)) * g["attn_k_norm"])
    v = lin(X, w["attn_v"]).view(B, T, 2, 128).transpose(1, 2)
    k, v = kvq(k, 128), kvq(v, 64)
    o = F.scaled_dot_product_attention(q, k.repeat_interleave(16, 1), v.repeat_interleave(16, 1), is_causal=True)
    return o.transpose(1, 2).reshape(B, T, 4096) * torch.sigmoid(lin(X, w["attn_gate"]))


def att(x, g, w):
    return x + rms(lin(heads(rms(x) * g["attn_norm"], g, w), w["attn_output"]), 1e-8) * g["post_attention_norm"]


def mid(y, w):
    return F.silu(lin(y, w["ffn_gate"])) * lin(y, w["ffn_up"])


def ffn(x, g, w, z=None, part=None):
    """z: 20tok/s版の「効いている部品だけ」の計算。part が True の単語 (答えの部分) だけに使う"""
    y = rms(x) * g["ffn_norm"]
    o = lin(mid(y, w), w["ffn_down"])
    if z is not None:
        o = torch.where(part[..., None], Sparse.run(z, y, w["ffn_gate"]), o)
    return x + rms(o, 1e-8) * g["post_ffw_norm"]


def logp(z):
    return F.log_softmax(CAP * torch.tanh(z * SCALE / CAP), -1)


class Sparse:
    """20tok/s版の計算: ゲートが大きい部品だけ正確に計算し、残りは見積もりで足す"""

    def __init__(self, path, est=None):  # est: 作り直した見積もり (glimmer_est.py の est-*.pt)
        self.path, self.m = path, np.memmap(path, np.uint8, "r")
        self.est = torch.load(est, map_location="cpu") if est else None
        h = self.m[:4096].tobytes()
        assert h[:8] == b"MUSEFFN3", path
        self.n, _, _, self.K = struct.unpack_from("<4I", h, 8)
        self.l = {struct.unpack_from("<I", h, 88 + 16 * i)[0]: struct.unpack_from("<IQ", h, 92 + 16 * i) for i in range(self.n)}
        if self.est:
            self.l = {l: v for l, v in self.l.items() if l in self.est}

    def rows(self, l):  # up と down の行 (大きいので、別のスレッドから先に読めるように分けてある)
        R, p = self.l[l]
        K = self.K
        nf = 4 * E + 6 * NF + 16 + R + K * (NF + E + R)
        b = np.empty(NF * E, np.uint8)
        with open(self.path, "rb", buffering=0) as f:
            f.seek(p + (nf * 4 + (K + 1) * R * E + 4095) // 4096 * 4096 + NF * E // 8)
            m, g = memoryview(b), 0
            while g < len(b):
                g += f.readinto(m[g:g + (32 << 20)])
        return b

    def load(self, l, rows=None):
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
        rows = torch.from_numpy(self.rows(l) if rows is None else rows)
        z["u"], z["d"] = torch.empty((NF, E), dtype=BF, device=DEV), torch.empty((NF, E), dtype=BF, device=DEV)
        for i in range(0, NF, 2048):
            j = min(NF, i + 2048)
            b = rows[i * E:j * E].to(DEV).view(j - i, 2, E // 64, 32)
            b = (torch.cat((b & 15, b >> 4), 3).view(j - i, 2, E).float() - 8)
            z["u"][i:j] = (b[:, 0] * z["tu"][i:j, None]).to(BF); z["d"][i:j] = (b[:, 1] * z["td"][i:j, None]).to(BF)
        k = float(z["thr"][0]) / z["sc"].clamp_min(1e-12)
        v = k.clamp_min(1.0)
        for _ in range(60):
            v = k * (1 + torch.exp(-v))
        z["gt"], z["dT"] = v, z.pop("d").T.contiguous()
        return Sparse.put(z, self.est[l]) if self.est else z

    @staticmethod
    def put(z, c):  # 残りの見積もりを差しかえる
        c = {k: v.to(DEV) for k, v in c.items()}
        z.update(out=c["out"], con=c["con"], P=c["P"].float() * c["ps"][:, None], M=c["M"].float() * c["ms"][:, None])
        if "P4" in c:  # 一部を 4bit にした見積もり
            z["P"] = torch.cat((z["P"], c["P4"].float() * c["ps4"][:, None] * c["pin"])); z["M"] = torch.cat((z["M"], c["M4"].float() * c["ms4"][:, None] * c["mc"]))
        return z

    @staticmethod
    def run(z, y, gate):
        return (Sparse.core(z, y, gate) + (y @ z["P"].T) @ z["M"] + z["con"]) * z["out"]

    @staticmethod
    def core(z, y, gate):  # 正確に計算する分だけ
        g = lin(y, gate)
        a = F.silu(g) * lin(y * z["xin"], z["u"])
        return lin((a - z["mean"]) * (g >= z["gt"]), z["dT"])


# ---- 文章
class Docs:
    """文章を、長さが近いものどうしで組にする (むだな計算を減らす)"""

    def __init__(self, z, k, bs=4, pick=None):
        ids, p, n, ja = (z[f"{k}_{x}"] for x in ("ids", "p", "n", "ja"))
        if pick is not None:
            ids, p, n, ja = ids[pick], p[pick], n[pick], ja[pick]
        cut = int(env("V2_TEST", "0"))  # 動作確認用: 文章を短くする
        if cut:
            n = np.minimum(n, cut); p = np.minimum(p, cut // 2)
        self.ids, self.p, self.n, self.ja = ids, p, n, ja
        o = np.argsort(-n, kind="stable")
        self.b = [(o[i:i + bs], int(n[o[i:i + bs]].max())) for i in range(0, len(o), bs)]

    def embed(self, table):  # table: 単語番号 → 正規化ずみのベクトル
        return [table(self.ids[i, :L]).to(BF).to("cpu") for i, L in self.b]

    def ans(self, k):  # 答えの部分 (20tok/s版の計算を使うところ)
        i, L = self.b[k]
        return torch.from_numpy(np.arange(L)[None] >= self.p[i][:, None]).to(DEV)

    def use(self, k, lo=170):  # 圧縮の手がかりに使うところ (はじめの決まり文句と、うしろの空きは除く)
        i, L = self.b[k]
        a = np.arange(L)[None]
        return torch.from_numpy((a >= min(lo, L // 4)) & (a < self.n[i][:, None])).to(DEV)


def table(src, uni):
    """単語の表。src: [(Gguf, 行の番号), ...]"""
    e = rms(torch.cat([g.rows("token_embd.weight", [r]) for g, r in src]))
    pos = np.full(1 << 18, -1, np.int64); pos[uni] = np.arange(len(uni))
    return lambda ids: e[torch.from_numpy(pos[ids]).to(DEV)]


def head(T8, keep):  # 出力の表 (Q8_0) から、使う単語の行だけ
    f = OUT / "output.bin"
    d = T8.t["output.weight"][0]
    rb = d[0] // 32 * 34
    if not f.exists():
        with open(str(f) + ".part", "wb") as o:
            for i in range(0, d[1], 16384):
                n = min(16384, d[1] - i); k = keep[(keep >= i) & (keep < i + n)] - i
                o.write(memoryview(T8.raw("output.weight", i * rb, n * rb).reshape(n, rb)[k]).cast("B"))
        os.replace(str(f) + ".part", f)
    b = np.memmap(f, np.uint8, "r").reshape(len(keep), rb)
    w = torch.empty((len(keep), E), dtype=BF, device=DEV)
    for i in range(0, len(keep), 8192):
        w[i:i + 8192] = decode(np.array(b[i:i + 8192]).reshape(-1), [E, min(8192, len(keep) - i)], 8).to(BF)
    return w


def score(D, X, T, on, O, new=None, pos=None):
    """答えの単語について、元のモデル (T) とのずれ・一致。文章ごと。on: 元のモデルの出力の倍率、new: 測るモデルの出力の倍率 (学習したモデルでは元と違う)"""
    r = np.zeros((len(D.n), 3))
    for k, (idx, L) in enumerate(D.b):
        for j, i in enumerate(idx):
            a, n = int(D.p[i]), int(D.n[i])
            s = slice(a - 1, n - 1)
            b = logp(lin(rms(T[k][j, s].to(DEV)) * on, O)); q = logp(lin(rms(X[k][j, s].to(DEV)) * (on if new is None else new), O))
            y = torch.from_numpy(pos[D.ids[i, a:n]]).to(DEV)
            r[i] = [float((b.exp() * (b - q)).sum(-1).mean()), 100 * float((q.argmax(-1) == b.argmax(-1)).float().mean()), float(-q.gather(1, y[:, None]).mean())]
    return r


def show(r, ja):
    a, b = r[ja].mean(0), r[~ja].mean(0)
    return f"日本語 ずれ {a[0]:.4f} 一致 {a[1]:.1f}% / 英語・コード ずれ {b[0]:.4f} 一致 {b[1]:.1f}%"
