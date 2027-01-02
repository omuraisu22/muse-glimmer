#!/usr/bin/env python3
"""最後の答えを見ながら、倍率だけを学習する。重みの中身 (どの段を選んだか) と容量・速さは変わらない。
学習するもの: 12〜51層の、256個ごとの倍率・行ごとの倍率・正規化の倍率。
新しい文章を TR_CHUNK 本ずつ、(1) 元のモデルに読ませる (2) 学習する (3) 選ぶ用の文章で確かめる、をくり返す。
途中で止めても、次に起動すると続きから始まる。最後に、一番良かった倍率で新しいモデルを書き出す。
TR_EST=名前 を付けると、普段使う形 (0〜10層は部品しぼり) のまま学習し、部品しぼりの見積もり (est-名前.pt) も一緒に直す。
このとき 0〜11層の FFN の重みと ffn_norm は動かさない (1bit版で部品を選ぶところが、もとの重みに合わせてあるため)。
TR_LORA=32 を付けると、TR_LORA_ON の重みの横に「直し役」(LoRA、入力を32個に縮めて出力へ広げる小さな重み) を足して、一緒に学習する。
このときはモデルを書き出さず、best.pt と lora.npz (直し役だけ) を残す。
TR_FINE=F190 を付けると、「清書」(muse-fine-F190.bin。CPU が大事な部品だけ直す分) が入った形のまま学習する。清書のほうも、行ごとの倍率だけをいっしょに学習して、muse-fine-<新しい名前>.bin に書き出す (TR_FINE_FIX=1 なら変えない)。
TR_FRONT=e9 を付けると、学習しない 0〜10層は、CPU の部品しぼりと見積もり (est-e9.pt) の入った形で流す。
「分け合い」のモデル (cpu.<層>.pt がある) なら、CPU が持つ部品の行ごとの倍率も、いっしょに学習する。「あと足し」(glimmer_side.py) が付いていれば、その倍率も。"""
import shutil
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_eval import find
from glimmer_make import dense
from glimmer_est import int8, write_fix

BASE, NAME = env("TR_BASE", "V130"), env("TR_NAME", "V131")
DIR = OUT / NAME
RES = ROOT / "loop" / "learn-result.json"
TRAIN = Path(env("TR_TRAIN", str(ROOT / "loop" / "glimmer-train2.npz")))
EST, KEEP = env("TR_EST", ""), 12  # KEEP: この層より前の FFN の重みは動かさない
NCPU = int(env("TR_CPU", "0"))  # FFN を CPU で計算する層の数。この層より前の FFN の重みと ffn_norm は動かさない (補助ファイルの 1bit版や行が、もとの重みに合わせてあるため)
L0 = int(env("TR_L0", "0" if EST else "12"))  # この層から後ろを学習する
CHUNK, ROUNDS = int(env("TR_CHUNK", "120")), int(env("TR_ROUNDS", "8"))
LR, BS = float(env("TR_LR", "5e-4")), 4
LORA, LON = int(env("TR_LORA", "0")), env("TR_LORA_ON", "ffn_down,attn_output").split(",")
LMUL = float(env("TR_LORA_LR", "10"))  # 直し役の歩幅は、倍率の何倍か
FINE, FRONT = env("TR_FINE", ""), env("TR_FRONT", "")
CP = ("c_g", "c_u", "c_d", "c_e")  # 「清書」の行ごとの倍率 (gate、up、down、down の誤差)
PP = ("p_g", "p_u", "p_d")  # 「分け合い」で CPU が持つ部品の、行ごとの倍率 (gate、up、down)
SOON = int(env("TR_SOON", "2"))  # 「あと足し」を、遅らせずにすぐ足す層の数 (うしろから)
QQ = ("q_r", "q_o", "q_b")  # 「あと足し」(glimmer_side.py) の、縮めた数ごとの倍率・出力ごとの倍率・足す数
SIZE = {}  # 直し役の大きさの目安: (層, 重み) → 入力と出力の大きさ
AVG = float(env("TR_AVG", "0"))  # 0.95 なら、倍率そのものではなく、最近の約20歩をならした平均で確かめて、書き出す (1歩に文章4本なので、1歩ごとのゆれが大きい)
EVERY = int(env("TR_EVERY", "10"))  # 何歩ごとに、選ぶ用の文章で確かめるか
F16 = {10: 80, 11: 108}  # 256個のまとまりの中の、倍率 (16bitの小数) の場所。ほかの形式は先頭
OWN = float(env("TR_OWN", "0"))  # 学習用の文章のうち、Glimmer 自身が書いた文章 (glimmer-own.npz) の割合
nm = lambda l, x: f"blk.{l}.{x}.weight"


def mixed(z, n):
    """よその模範解答と、Glimmer 自身が書いた文章を、割合 OWN でまぜる (ふだんの会話で出てくるのは、自分で書いた文章のほう)"""
    o, L, r = np.load(ROOT / "loop" / "glimmer-own.npz"), z["tr_ids"].shape[1], np.random.default_rng(5); A, B = iter(r.permutation(len(z["tr_n"]))), iter(r.permutation(len(o["tr_n"]))); q = {k: [] for k in ("ids", "p", "n", "ja")}
    while len(q["n"]) < n:
        s, it = (o, B) if r.random() < OWN else (z, A); i = next(it, None)
        if i is None:
            break
        m = min(int(s["tr_n"][i]), L)
        if m - int(s["tr_p"][i]) < 40:
            continue
        for k, v in (("ids", s["tr_ids"][i][:L]), ("p", int(s["tr_p"][i])), ("n", m), ("ja", bool(s["tr_ja"][i]))):
            q[k].append(v)
    return {"tr_" + k: np.stack(v) if k == "ids" else np.array(v) for k, v in q.items()}


def unpack(b, R, t):
    """q2_K と q3_K を GPU で戻す (動かさない重み用。8bit に直すより読む量が 1/3 で済む)"""
    sh = torch.arange(0, 8, 2, device=DEV, dtype=torch.uint8)[None, None, :, None]
    c = b.view(-1, TYPES[t][2])
    o = torch.empty((len(c), 256), dtype=BF, device=DEV)
    for i in range(0, len(c), 1 << 17):
        v = c[i:i + (1 << 17)].to(DEV)
        n = len(v)
        f = lambda a: v[:, a:a + 2].contiguous().view(torch.float16).float()
        if t == 10:
            sc, q = v[:, :16], ((v[:, 16:80].reshape(n, 2, 1, 32) >> sh) & 3).reshape(n, 16, 16)
            w = (f(80) * (sc & 15))[..., None] * q - (f(82) * (sc >> 4))[..., None]
        else:
            q = ((v[:, 32:96].reshape(n, 2, 1, 32) >> sh) & 3).reshape(n, 256).float()
            m = ((v[:, None, :32] >> torch.arange(8, device=DEV, dtype=torch.uint8)[None, :, None]) & 1).reshape(n, 256)
            a = v[:, 96:108].int()
            sc = torch.cat((a[:, :8] & 15, a[:, :8] >> 4), 1) | (((a[:, 8:12].repeat(1, 4) >> (2 * (torch.arange(16, device=DEV) // 4))) & 3) << 4)
            w = (q - 4 * (1 - m.float())).view(n, 16, 16) * (f(108) * (sc - 32))[..., None]
        o[i:i + (1 << 17)] = w.reshape(n, 256).to(BF)
    return o.view(R, -1)


AHEAD, POOL = {}, ThreadPoolExecutor(2)  # 次に使う重みを、GPU が計算している間に読んでおく


class Mat:
    """1つの重み。自作の形式と IQ2_XXS はそのまま、ほかの形式は 8bit＋16個ごとの倍率に直してファイルに置き、使うときだけ GPU に広げる"""

    def __init__(self, A, name, fixed=False):
        self.d, self.t, _ = A.t[name]
        self.fixed = fixed and self.t in (10, 11)
        self.tr = self.t == 16 and ".ffn_" in name and "-TR-" in str(A.path)
        f = OUT / "cache" / (BASE + ("-raw-" if self.fixed else "-") + name)
        if not f.exists():
            f.parent.mkdir(exist_ok=True)
            with open(str(f) + ".part", "wb") as o:
                if self.t == 16 or self.fixed:
                    o.write(memoryview(A.raw(name)))
                else:
                    w = A.w(name).float().view(self.d[1], -1, 16)
                    a = w.abs().amax(-1).clamp_min(1e-30) / 127
                    o.write(memoryview((w / a[..., None]).round().to(torch.int8).cpu().numpy()).cast("B")); o.write(memoryview(a.cpu().numpy()).cast("B"))
            os.replace(str(f) + ".part", f)
        self.f, self.n = f, f.stat().st_size

    def read(self):
        b = np.empty(self.n, np.uint8)
        with open(self.f, "rb", buffering=0) as h:
            m, g = memoryview(b), 0
            while g < self.n:
                g += h.readinto(m[g:g + (32 << 20)])
        return b

    def get(self, sd):
        C, R = self.d[:2]
        b = AHEAD.pop(self, None)
        b = b.result() if b else self.read()
        if self.fixed:
            return unpack(torch.from_numpy(b), R, self.t)
        if self.t == 16:
            w = dense(torch.from_numpy(b).view(R, -1)) if self.tr else decode(b, [C, R], 16)
        else:
            n = R * C
            w = torch.from_numpy(b[:n].view(np.int8)).to(DEV).to(BF).view(R, -1, 16)
            w = w * torch.from_numpy(b[n:].view(np.float32)).to(DEV).view(R, -1, 1).to(BF)
        if sd is None:
            return w.view(R, C)
        w = w.view(R, C // 256, 256)
        w *= torch.exp(sd).to(BF)[..., None]
        return w.view(R, C)


class MatN:
    """glimmer_remake.py で作り直した重み。回転と、部品の並べかえは戻さずに使う (GPU で実際に計算するときと同じ)"""

    def __init__(self, A, name):
        from glimmer_remake import unpack2
        self.f, self.enc, self.un = A.dir / name, A.enc, unpack2
        q = torch.load(self.f, map_location="cpu"); self.d, self.rot, self.t, self.tr, self.n = list(q["d"]), bool(q.get("rot")), q.get("t", -1), False, self.f.stat().st_size

    def read(self):
        return torch.load(self.f, map_location="cpu")

    def get(self, sd):
        from glimmer_remake import reopen
        q = AHEAD.pop(self, None); q = q.result() if q else self.read(); R, C = self.d[1], self.d[0]
        if sd is None and self.t in (10, 11):  # CPU で計算する層の、動かさない重み
            return unpack(q["ggml"], R, self.t)
        w = reopen(self.enc, q, raw=True)
        if sd is not None:
            w = w.contiguous().view(R, C // 256, 256); w *= torch.exp(sd).to(BF)[..., None]
        return w.view(R, C)


class LinD(torch.autograd.Function):
    """掛け算。後ろ向きのときに、256個ごとの倍率の傾きも出す"""

    @staticmethod
    def forward(ctx, x, w, sd):
        ctx.x, ctx.w = x.detach().to(BF), w
        return F.linear(ctx.x, w).float()

    @staticmethod
    def backward(ctx, g):
        w, x, gb = ctx.w, ctx.x.reshape(-1, ctx.x.shape[-1]), g.reshape(-1, g.shape[-1])
        s = gb.abs().amax().clamp_min(1e-30)  # 小さすぎる数が消えないように大きさをそろえる
        gb = (gb / s).to(BF)
        gx = (gb @ w).float().view(ctx.x.shape) * s
        gd = torch.empty((w.shape[0], w.shape[1] // 256), device=w.device)
        for i in range(0, len(w), 4096):
            gd[i:i + 4096] = ((gb[:, i:i + 4096].T @ x) * w[i:i + 4096]).view(-1, w.shape[1] // 256, 256).float().sum(-1)
        return gx, None, gd * s


class Lin0(torch.autograd.Function):  # 動かさない重みとの掛け算
    @staticmethod
    def forward(ctx, x, w):
        ctx.w = w
        return F.linear(x.to(BF), w).float()

    @staticmethod
    def backward(ctx, g):
        s = g.abs().amax().clamp_min(1e-30)
        return ((g / s).to(BF) @ ctx.w).float() * s, None


def spread(v):  # 行ごとの大きさ
    return (v ** 2).mean(-1, keepdim=True).sqrt()


def est(z, p):  # 学習した分を足した見積もり
    q = {k: z[k] + spread(z[k]) * p["e_" + k].to(DEV) for k in ("P", "M", "con")}
    return {**q, "out": z["out"] * torch.exp(p["e_out"].to(DEV))}


class Part:
    """「分け合い」で CPU が持つ部品の重み。回転した入力で使う"""

    def __init__(self, f):
        self.f = f; c = torch.load(f, map_location="cpu"); self.n, self.r = len(c["sel"]), len(c["sp"]) if "sp" in c else 0

    def read(self):
        return torch.load(self.f, map_location="cpu")

    def get(self):
        q = AHEAD.pop(self, None); c = q.result() if q else self.read(); f = lambda k: (c["q" + k].to(DEV).float() * c["s" + k].to(DEV)[:, None]).to(BF)
        o = {"g": f("g"), "u": f("u"), "d": (c["qd"].to(DEV).float() * c["od"].to(DEV)[:, None] * c["sd"].to(DEV)).to(BF)}
        if "qp" in c:  # あと足し
            o.update(P=(c["qp"].to(DEV).float() * c["sp"].to(DEV)[:, None]).to(BF), M=(c["qm"].to(DEV).float() * c["om"].to(DEV)[:, None] * c["sm"].to(DEV)).to(BF), b=c["bm"].to(DEV), bs=c["bs"])
        return o


def layer(kind, x, g, w, p, z=None, part=None, fi=None, cp=None):
    """cp: 「分け合い」で CPU が持つ部品の重み。fi: 「清書」の中身。清書の分は、次の層の注意のあとで足すので、FFN の答えを (x, 清書の分) の2枚重ねにして返す"""
    N = lambda n: g[n] * torch.exp(p[n]) if n in p else g[n]

    def M(n, y):
        if n in g.get("rot", ()):  # 入力を 128個ずつ回転してから掛ける
            y = ((y * g["sg"][y.shape[-1]]).view(*y.shape[:-1], -1, 128) @ g["had"]).view(y.shape)
        o = LinD.apply(y, w[n], p["d_" + n]) * torch.exp(p["s_" + n]) if "d_" + n in p else Lin0.apply(y, w[n])
        if "lb_" + n in p:  # 直し役
            k = g["l"], n
            if k not in SIZE:
                SIZE[k] = float((y.detach() ** 2).mean().sqrt()), float((o.detach() ** 2).mean().sqrt())
            a, b = SIZE[k]
            o = o + (y @ p["la_" + n].T) @ p["lb_" + n] * (b / a / (y.shape[-1] * LORA) ** .5)
        return o
    if kind == "ffn":
        y = rms(x) * N("ffn_norm")
        if z is not None:  # 答えの部分は部品しぼり、質問の部分は全部計算
            o = torch.zeros_like(y)
            a, b = y[part], y[~part]
            if len(b):
                o = o.index_put((~part,), Lin0.apply(F.silu(Lin0.apply(b, w["ffn_gate"])) * Lin0.apply(b, w["ffn_up"]), w["ffn_down"]))
            if len(a):
                v, e = Lin0.apply(a, w["ffn_gate"]), est(z, p)
                h = (F.silu(v) * Lin0.apply(a * z["xin"], z["u"]) - z["mean"]) * (v >= z["gt"])
                o = o.index_put((part,), (Lin0.apply(h, z["dT"]) + (a @ e["P"].T) @ e["M"] + e["con"]) * e["out"])
            return x + rms(o, 1e-8) * N("post_ffw_norm")
        if fi is not None:
            from glimmer_fine import Clean, NOW
            a, u = M("ffn_gate", y), M("ffn_up", y); v = M("ffn_down", F.silu(a) * u); rr = torch.rsqrt((v ** 2).mean(-1, keepdim=True) + 1e-8); c = Clean.apply(y.view(-1, E), a.view(-1, NF), u.view(-1, NF), fi, *(p.get(k) for k in CP if "c_g" in p)).view(x.shape) * rr; x = x + v * rr * N("post_ffw_norm")
            return x + c if g["l"] == LAYERS - 1 or NOW else torch.stack((x, c))
        v = M("ffn_down", F.silu(M("ffn_gate", y)) * M("ffn_up", y))
        if cp is not None:
            r = ((y * g["sg"][E]).view(*y.shape[:-1], -1, 128) @ g["had"]).view(y.shape); k = [torch.exp(p[a]) if a in p else 1 for a in PP]; v = v + Lin0.apply(F.silu(Lin0.apply(r, cp["g"]) * k[0]) * Lin0.apply(r, cp["u"]) * k[1] * k[2], cp["d"])
        x = x + rms(v, 1e-8) * N("post_ffw_norm")
        if cp is not None and "P" in cp:  # 「あと足し」: 次の層の注意のあとで足す (51層の直前と最後だけは、すぐに足す)
            k = [p.get(a) for a in QQ]; e_ = lambda t: 1 if t is None else torch.exp(t); o = Lin0.apply(Lin0.apply(r, cp["P"]) * e_(k[0]), cp["M"]) * e_(k[1]) + cp["b"] + (0 if k[2] is None else k[2] * cp["bs"])
            o = (o.view(*o.shape[:-1], -1, 128) @ g["had"]).view(o.shape) * g["sg"][E]; return x + o if g["l"] >= LAYERS - SOON else torch.stack((x, o))
        return x
    x, late = (x[0], x[1]) if x.dim() == 4 else (x, 0)
    B, T = x.shape[:2]
    X = rms(x) * N("attn_norm")
    R = rope if g["rope"] else (lambda v: v)
    q = R(rms(M("attn_q", X).view(B, T, 32, 128).transpose(1, 2)) * N("attn_q_norm"))
    k = R(rms(M("attn_k", X).view(B, T, 2, 128).transpose(1, 2)) * N("attn_k_norm"))
    v = M("attn_v", X).view(B, T, 2, 128).transpose(1, 2)
    o = F.scaled_dot_product_attention(q, k.repeat_interleave(16, 1), v.repeat_interleave(16, 1), is_causal=True)
    return x + late + rms(M("attn_output", o.transpose(1, 2).reshape(B, T, 4096) * torch.sigmoid(M("attn_gate", X))), 1e-8) * N("post_attention_norm")


PARTS = (("att", AT, NORM[:4]), ("ffn", FF, NORM[4:]))


def main():
    begin()
    DIR.mkdir(exist_ok=True)
    T8 = Gguf(Q8); made = (OUT / BASE).is_dir() and any((OUT / BASE).glob("blk.*"))  # glimmer_remake.py で作り直したモデルから始める
    if made:
        from glimmer_attr import open_
        import glimmer_remake as re_, glimmer_lab as lab
        A = open_(BASE, T8); p_ = A.path
    else:
        p_ = find(BASE); A = Gguf(p_)
    z, zt = np.load(DATA), np.load(TRAIN)
    zt = mixed(zt, CHUNK * ROUNDS) if OWN else zt
    keep = z["keep"]
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep))
    small = A.t["token_embd.weight"][0][1] == len(keep)
    tiny = int(env("V2_TEST", "0")) > 0
    val, ev = Docs(z, "val", pick=np.array([0, 9]) if tiny else None), Docs(z, "ev", pick=np.array([0, 20]) if tiny else None)
    O, on, on8 = None, A.w("output_norm.weight"), T8.w("output_norm.weight")  # on8: 元のモデルのほう (学習したモデルから始めると違う)
    G_ = {l: {**norms(A, l), "l": l} for l in range(L0, LAYERS)}
    say(f"{BASE} の倍率を学習します ({L0}〜{LAYERS - 1}層、{CHUNK}本 × {ROUNDS}回)。はじめに重みを読みやすい形にします")
    W = {(l, x): MatN(A, nm(l, x)) if made and nm(l, x) in A.take else Mat(A, nm(l, x), bool(EST) and l < KEEP and x in FF) for l in range(L0, LAYERS) for x in AT + FF}
    for l in range(L0, LAYERS) if made else ():
        G_[l].update(rot={x for x in AT + FF if getattr(W[l, x], "rot", False)}, sg=re_.SG, had=lab.HAD)
    zero = lambda *s: torch.zeros(s, device=DEV)
    CPU = {l: Part(A.dir / f"cpu.{l}.pt") for l in range(L0, LAYERS) if made and (A.dir / f"cpu.{l}.pt").exists()}; cpu = lambda l, kind: CPU[l].get() if kind == "ffn" and l in CPU else None
    if CPU:
        say(f"「分け合い」: {min(CPU)}〜{max(CPU)}層の部品のうち {CPU[max(CPU)].n}個は CPU の分です")
    sp = Sparse(SPARSE, OUT / f"est-{EST}.pt") if EST else None
    FL, fs = None, Sparse(SPARSE, OUT / f"est-{FRONT}.pt") if FRONT else None
    if FINE:
        import glimmer_fine as gf
        FL = gf.Load(FINE); say(f"「清書」 {FL.f.name.split('-')[-1]} が入った形で学習します ({min(FL.t)}〜{max(FL.t)}層)")

    def clean(l, kind):
        if not FL or kind != "ffn" or l not in FL.t:
            return None
        b = AHEAD.pop(("fi", l), None)
        return gf.Clean.open(b.result() if b else gf.Clean.pack(FL, l))

    def slow(l):
        if not sp or l not in sp.l:
            return None
        b = AHEAD.pop(("sp", l), None)
        return sp.load(l, b.result() if b else None)

    def ahead(l, kind, step):  # (l, kind) の次に使うものを読み始める。step: 1=前向き、-1=後ろ向き
        if step == (1 if kind == "att" else -1):
            kind = "ffn" if kind == "att" else "att"
        else:
            l, kind = l + step, "ffn" if kind == "att" else "att"
        if not L0 <= l < LAYERS:
            return
        for x in AT if kind == "att" else FF:
            if W[l, x] not in AHEAD:
                AHEAD[W[l, x]] = POOL.submit(W[l, x].read)
        if kind == "ffn" and l in CPU and CPU[l] not in AHEAD:
            AHEAD[CPU[l]] = POOL.submit(CPU[l].read)
        if kind == "ffn" and sp and l in sp.l and ("sp", l) not in AHEAD:
            AHEAD["sp", l] = POOL.submit(sp.rows, l)
        if kind == "ffn" and FL and l in FL.t and ("fi", l) not in AHEAD:
            AHEAD["fi", l] = POOL.submit(gf.Clean.pack, FL, l)
    free_ = lambda l, x: not ((EST and l < KEEP or l < NCPU) and x in FF + ("ffn_norm",))  # 動かしてよいか
    P = {l: {**{n: zero(*G_[l][n].shape) for n in NORM if free_(l, n)}, **{"s_" + x: zero(W[l, x].d[1]) for x in AT + FF if free_(l, x)},
             **{"d_" + x: zero(W[l, x].d[1], W[l, x].d[0] // 256) for x in AT + FF if free_(l, x)}} for l in range(L0, LAYERS)}
    for l in sp.l if sp else []:
        if l in P:  # 見積もりの分は大きいので CPU に置く
            c = sp.est[l]
            P[l].update({"e_P": torch.zeros(c["P"].shape), "e_M": torch.zeros(c["M"].shape), "e_con": torch.zeros(E), "e_out": torch.zeros(E)})
    if LORA:
        torch.manual_seed(7)
        for l in P:
            for n in LON:
                (C_, R_), _ = W[l, n].d[:2], 0
                P[l]["la_" + n], P[l]["lb_" + n] = torch.randn((LORA, C_), device=DEV), zero(LORA, R_)
        say(f"直し役 {LORA}個 × {'・'.join(LON)}、合わせて {sum(v.numel() for q in P.values() for n, v in q.items() if n[:3] in ('la_', 'lb_')) * 2 / 2**20:.0f}MB (16bitのとき)")
    if FL and env("TR_FINE_FIX", "") != "1":
        for l in FL.t:
            if l in P:
                P[l].update({k: zero(FL.t[l][3]) for k in CP[:3]}); P[l].update({CP[3]: zero(FL.t[l][5])} if FL.t[l][5] else {})
    for l in CPU:
        P[l].update({k: zero(CPU[l].n) for k in PP}); P[l].update(dict(zip(QQ, (zero(CPU[l].r), zero(E), zero(E)))) if CPU[l].r else {})
    home = lambda n: "cpu" if n.startswith("e_") else DEV
    P["on"] = {"on": zero(E)}
    m1, m2 = ({l: {n: torch.zeros(v.shape) for n, v in q.items()} for l, q in P.items()} for _ in range(2))  # GPUメモリを空けるため、CPU に置く
    pa = {l: {n: v.cpu().clone() for n, v in q.items()} for l, q in P.items()} if AVG else None
    f = DIR / "state.pt"
    st = dict(round=0, step=0, adam=0, scale=1., best=None, hist=[])
    if f.exists():
        ck = torch.load(f, map_location="cpu")
        P, m1, m2, st = {l: {n: v.to(home(n)) for n, v in q.items()} for l, q in ck["P"].items()}, ck["m1"], ck["m2"], ck["st"]
        pa = ck.get("pa") if AVG else None
        SIZE.update(st.get("size", {}))
    total = ROUNDS * (CHUNK // BS)

    def front(D, name):  # 元のモデルは最後まで、学習するモデルは L0 の手前まで流す
        h = OUT / f"{name}{FRONT and '-' + FRONT}.pt"
        if h.exists():
            return torch.load(h)
        uni = np.unique(D.ids)
        T = D.embed(table([(T8, i) for i in uni], uni))
        X = D.embed(table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni))
        g8_, ga_ = [norms(T8, l) for l in range(LAYERS)], [norms(A, l) for l in range(LAYERS)]  # 下の read と同じファイルを同時に読むと壊れるので、先に全部読んでおく
        with ThreadPoolExecutor(1) as ex:
            read = lambda l: {x: T8.raw(nm(l, x)) for x in AT + FF}
            nxt, t0 = ex.submit(read, 0), time.time()
            for l in range(LAYERS):
                raw = nxt.result(); nxt = ex.submit(read, l + 1) if l + 1 < LAYERS else None
                g, g8 = ga_[l], g8_[l]
                for names, fn in ((AT, att), (FF, ffn)):
                    for S, get in ((T, lambda x: decode(raw.pop(x), *T8.t[nm(l, x)][:2]).to(BF)), (X, lambda x: A.w(nm(l, x)).to(BF))):
                        if S is X and l >= L0:
                            continue
                        w = {x: get(x) for x in names}; zs = fs.load(l) if fs and S is X and names is FF and l in fs.l else None
                        for k in range(len(S)):
                            S[k] = fn(S[k].to(DEV).float(), g8 if S is T else g, w, *((zs, D.ans(k)) if zs is not None else ())).to(BF).to("cpu")
                        del w, zs; free()
                if l % 13 == 12:
                    print(f"    元のモデルに読ませています {l + 1}/{LAYERS}層 {time.time() - t0:.0f}秒", flush=True)
        save((T, X), h)
        return T, X

    def check(D, T, X):
        X = [x.to(DEV) for x in X]
        for l in range(L0, LAYERS):
            for kind, names, _ in PARTS:
                w, z_, fi, cp = {x: W[l, x].get(P[l].get("d_" + x)) for x in names}, slow(l) if kind == "ffn" else None, clean(l, kind), cpu(l, kind)
                ahead(l, kind, 1)
                p = P[l] if z_ is None else {n: v.to(DEV) for n, v in P[l].items()}
                for k in range(len(X)):
                    X[k] = layer(kind, X[k].float(), G_[l], w, p, z_, D.ans(k), fi, cp).to(BF)
                del w, z_, p, fi, cp
        free()
        o = O.to(DEV)
        r = score(D, X, T, on8, o, new=on * torch.exp(P["on"]["on"]), pos=pos)
        del o; free()
        return r

    vs, es = front(val, f"{BASE}-{L0}-val"), front(ev, f"{BASE}-{L0}-ev")
    O = head(T8, keep).cpu(); free()
    if st["best"] is None:
        r = check(val, *vs)
        st["best"] = float(r[:, 0].mean()); st["hist"] = [st["best"]]
        e = check(ev, *es)
        say(f"学習の前  選ぶ用のずれ {st['best']:.4f}  採点用 {show(e, ev.ja)}")
        if not np.isfinite(st["best"]) or not np.isfinite(e).all():
            raise RuntimeError("計算が壊れています (nan)。学習を始めません")
        st["前"] = e.tolist()
        st["size"] = dict(SIZE)
        if LORA:  # 悪くなったときに、直し役のはじめの値へ戻れるように
            save(P, DIR / "best.pt")
    def look():  # 選ぶ用の文章で確かめる。悪くなっていたら、一番良かったところに戻して、歩幅を小さくする
        free()
        raw = {l: {n: v.cpu().clone() for n, v in q.items()} for l, q in P.items()} if AVG else None
        for l in P if AVG else ():  # ならした平均で確かめる
            for n in P[l]:
                P[l][n].copy_(pa[l][n])
        r = float(check(val, *vs)[:, 0].mean())
        st["hist"].append(r)
        note = ""
        if r < st["best"]:
            st["best"] = r; save(P, DIR / "best.pt"); note = "  → 一番良い"
        for l in P if AVG else ():
            for n in P[l]:
                P[l][n].copy_(raw[l][n])
        if r > st["best"] * 1.01:
            b = torch.load(DIR / "best.pt", map_location="cpu") if (DIR / "best.pt").exists() else None
            for l in P:
                for n in P[l]:
                    P[l][n].copy_(b[l][n]) if b else P[l][n].zero_()
                    m1[l][n].zero_(); m2[l][n].zero_()
                    if AVG:
                        pa[l][n].copy_(P[l][n])
            st["scale"] *= .4; st["adam"] = 0
            note = f"  → 悪くなったので、一番良かったところに戻して、歩幅を {LR * st['scale']:.1e} にします"
        say(f"  {st['step']}歩  選ぶ用のずれ {r:.4f} (はじめ {st['hist'][0]:.4f}、{100 * (r / st['hist'][0] - 1):+.1f}%){note}")

    while st["round"] < ROUNDS:
        r0, t0 = st["round"], time.time()
        s = np.arange(r0 * CHUNK, min((r0 + 1) * CHUNK, len(zt["tr_n"])))
        if len(s) < BS:
            break
        D = Docs(zt, "tr", BS, s)
        T, X = front(D, f"{BASE}-{L0}-tr{r0}")
        free()
        t1, ls = time.time(), []
        order = np.random.default_rng(100 + r0).permutation(len(D.b))
        for i_, k in enumerate(order):
            if r0 * (CHUNK // BS) + i_ < st["step"]:
                continue
            idx, L = D.b[k]
            x, H = X[k].to(DEV).float(), []
            for l in range(L0, LAYERS):
                for kind, names, _ in PARTS:
                    w, z_, fi, cp = {n: W[l, n].get(P[l].get("d_" + n)) for n in names}, slow(l) if kind == "ffn" else None, clean(l, kind), cpu(l, kind)
                    ahead(l, kind, 1)
                    H.append(x.to(BF).cpu()); x = layer(kind, x, G_[l], w, P[l], z_, D.ans(k), fi, cp)
                    del w, z_, fi, cp
            pt = torch.arange(L, device=DEV)[None]
            mk = (pt >= torch.as_tensor(D.p[idx], device=DEV)[:, None] - 1) & (pt < torch.as_tensor(D.n[idx], device=DEV)[:, None] - 1)
            xs, ts, n = x[mk], T[k].to(DEV)[mk], int(mk.sum())
            gz, go, lo, Og = [], zero(E), 0., O.to(DEV)
            for i in range(0, n, 256):
                with torch.enable_grad():
                    u, o = xs[i:i + 256].detach().requires_grad_(), P["on"]["on"].detach().requires_grad_()
                    t = logp(lin(rms(ts[i:i + 256]) * on8, Og)).detach()
                    q = logp(lin(rms(u) * (on * torch.exp(o)), Og))
                    loss = (t.exp() * (t - q)).sum() / n
                    a, b = torch.autograd.grad(loss, (u, o))
                gz.append(a); go += b; lo += float(loss.detach())
            gx = torch.zeros_like(x); gx[mk] = torch.cat(gz)
            g_ = {"on": {"on": go.cpu()}}
            del x, xs, ts, gz, u, o, t, q, loss, a, b, Og
            free()
            for l in reversed(range(L0, LAYERS)):
                g_[l] = {}
                for kind, names, own in reversed(PARTS):
                    w, z_, fi, cp = {n_: W[l, n_].get(P[l].get("d_" + n_)) for n_ in names}, slow(l) if kind == "ffn" else None, clean(l, kind), cpu(l, kind)
                    ahead(l, kind, -1)
                    ks = [k_ for k_ in list(own) + [a_ + n_ for a_ in ("s_", "d_", "la_", "lb_") for n_ in names] + (["e_P", "e_M", "e_con", "e_out"] if z_ else []) + (list(CP) if fi else []) + (list(PP + QQ) if cp else []) if k_ in P[l]]
                    with torch.enable_grad():
                        x1 = H.pop().to(DEV).float().requires_grad_()
                        p = {k_: P[l][k_].to(DEV).detach().requires_grad_() for k_ in ks}
                        y = layer(kind, x1, G_[l], w, p, z_, D.ans(k), fi, cp)
                    a = torch.autograd.grad(y, [x1] + [p[k_] for k_ in ks], gx)
                    gx = a[0]; g_[l].update(zip(ks, (v.cpu() for v in a[1:])))
                    del w, y, a, x1, p, z_, fi, cp
            st["step"] += 1
            c = st["step"]
            st["adam"] += 1
            ad = st["adam"]  # 学習の記録を消してからの歩数
            lr = LR * st["scale"] * min(1, ad / 5) * (.1 + .9 * .5 * (1 + np.cos(np.pi * min(1, c / total))))
            for l in P:  # Adam
                for n_, v in P[l].items():
                    g = g_[l][n_]
                    m1[l][n_].mul_(.9).add_(g, alpha=.1); m2[l][n_].mul_(.99).addcmul_(g, g, value=.01)
                    q = (m2[l][n_] / (1 - .99 ** ad)).sqrt()
                    v -= (lr * (LMUL if n_[:3] in ("la_", "lb_") else 1) * (m1[l][n_] / (1 - .9 ** ad)) / (q + q.mean() + 1e-20)).to(v.device)  # 答えにほとんど効かないものは、あまり動かさない
            if AVG:
                k_ = min(AVG, (1 + ad) / (10 + ad))
                for l in P:
                    for n_, v in P[l].items():
                        pa[l][n_].lerp_(v.cpu(), 1 - k_)
            ls.append(lo)
            if len(ls) == 1 and CUDA:
                torch.cuda.reset_peak_memory_stats()
            del g_, gx
            if c % EVERY == 0:
                look()
                save(dict(P=P, m1=m1, m2=m2, st=st, pa=pa), f)
            if i_ % 5 == 4 or i_ == 0:
                if not EST:  # 見積もりも学習するときは記録が大きいので、EVERY 歩ごとだけ書く
                    save(dict(P=P, m1=m1, m2=m2, st=st, pa=pa), f)
                say(f"  {r0 + 1}/{ROUNDS}回目 {i_ + 1}/{len(order)}  学習中のずれ {np.mean(ls[-5:]):.4f}  (1歩 {(time.time() - t1) / len(ls):.0f}秒、{vram()})")
        st["round"] += 1
        if st["step"] % EVERY:
            look()
        say(f"{r0 + 1}/{ROUNDS}回目おわり ({(time.time() - t0) / 60:.0f}分)")
        save(dict(P=P, m1=m1, m2=m2, st=st, pa=pa), f)
        try:
            (OUT / f"{BASE}-{L0}-tr{r0}.pt").unlink()
        except OSError:
            pass
        del T, X, D
    if not (DIR / "best.pt").exists():
        say("良くならなかったので、モデルは作りません。"); return
    P = {l: {n: v.to(home(n)) for n, v in q.items()} for l, q in torch.load(DIR / "best.pt", map_location="cpu").items()}
    if EST:  # 直した見積もりを書き出す
        C = {}
        for l in sp.l:
            if l in P:
                q = est(sp.load(l), P[l]); c = {"out": q["out"], "con": q["con"]}
                c["P"], c["ps"] = int8(q["P"]); c["M"], c["ms"] = int8(q["M"]); C[l] = {k: v.cpu() for k, v in c.items()}
        save(C, OUT / f"est-{NAME}.pt"); write_fix(C, ROOT / "loop" / f"est-{NAME}.fix")
    if FL and any("c_g" in q for q in P.values()):
        say(f"清書のファイルを書き出しました: {gf.Clean.write(FINE, NAME, {l: [P[l].get(k) for k in CP] for l in FL.t if l in P}).name}")
    e = check(ev, *es)
    say(f"学習の前  採点用 {show(np.array(st['前']), ev.ja)}")
    say(f"学習の後  採点用 {show(e, ev.ja)}")
    put(RES, json.dumps({"名前": NAME, "選ぶ用": st["hist"], "前": st["前"], "後": e.tolist(), "日本語か": ev.ja.tolist()}, ensure_ascii=False))
    if LORA:
        np.savez(DIR / "lora.npz", **{f"{l}.{n}.{k}": v for l in P if l != "on" for n in LON for k, v in (
            ("a", P[l]["la_" + n].cpu().numpy()), ("b", (P[l]["lb_" + n] * SIZE[l, n][1] / SIZE[l, n][0] / (P[l]["la_" + n].shape[1] * LORA) ** .5).cpu().numpy()))})
        say("できました: lora.npz"); return
    if made:  # 作り直したモデルのときは、倍率だけを掛けた新しいフォルダを作る (GGUF にするのは別の道具)
        say("学習した倍率を掛けた重みを書き出しています"); m_ = json.loads((A.dir / "meta.json").read_text(encoding="utf-8")); (DIR / "meta.json").write_text(json.dumps({"base": m_["base"], "fresh": True, "norm": "norm.pt", "plan": m_.get("plan")}), encoding="utf-8")
        save({**{k: v.cpu() for k, v in A.no.items()}, **{nm(l, n): (G_[l][n] * torch.exp(P[l][n])).cpu() for l in range(L0, LAYERS) for n in NORM if n in P[l]}, "output_norm.weight": (on * torch.exp(P["on"]["on"])).cpu()}, DIR / "norm.pt")
        for n_ in sorted(A.take):
            l, x = int(n_.split(".")[1]), n_.split(".")[2]; q = torch.load(A.dir / n_, map_location="cpu")
            if l >= L0 and "d_" + x in P[l]:
                k = (P[l]["d_" + x] + P[l]["s_" + x][:, None]).exp().cpu().T  # 列の組 × 行
                if "ggml" in q:
                    R, (C, _) = len(k[0]), q["d"][:2]; by, a = TYPES[q["t"]][2], F16.get(q["t"], 0); b = q["ggml"].numpy().reshape(R, C // 256, by)
                    v = b[:, :, a:a + 2].copy().view(np.float16); b[:, :, a:a + 2] = (v * k.T.numpy()[..., None]).astype(np.float16).view(np.uint8).reshape(R, C // 256, 2)
                    if q["t"] in (12, 13):  # q4_K と q5_K は、倍率が2つ (d, dmin)。先頭に並んでいる
                        v = b[:, :, 2:4].copy().view(np.float16); b[:, :, 2:4] = (v * k.T.numpy()[..., None]).astype(np.float16).view(np.uint8).reshape(R, C // 256, 2)
                    q["ggml"] = torch.from_numpy(b.reshape(-1))
                else:
                    q["s"] = [(o_, s_ * k[k.shape[0] - s_.shape[0]:, k.shape[1] - s_.shape[1]:]) for o_, s_ in q["s"]]
            save(q, DIR / n_)
        for l in CPU:
            c, k = CPU[l].read(), [P[l][a].cpu().exp() for a in PP]; c["sg"], c["su"], c["ru"], c["sd"], c["nd"] = c["sg"] * k[0], c["su"] * k[1], c["ru"] * k[1], c["sd"] * k[2], c["nd"] * k[2]
            if CPU[l].r:
                k = [P[l][a].cpu() for a in QQ]; c.update(sp=c["sp"] * k[0].exp(), om=c["om"] * k[1].exp(), bm=c["bm"] + k[2] * c["bs"])
            save(c, DIR / f"cpu.{l}.pt")
        say(f"できました: {DIR.name}"); return
    o = G / f"Muse-Glimmer-1.5-30B-TR-{NAME}.gguf"
    say("新しいモデルを書き出しています (約8GB)")
    t = Path(str(o) + ".part")
    shutil.copyfile(p_, t)
    with open(t, "r+b") as h:
        def put_(name, b):
            h.seek(A.base + A.t[name][2]); h.write(memoryview(np.ascontiguousarray(b)).cast("B"))
        put_("output_norm.weight", (on * torch.exp(P["on"]["on"])).cpu().numpy())
        for l in range(L0, LAYERS):
            for n in NORM:
                if n not in P[l]:
                    continue
                put_(nm(l, n), (G_[l][n] * torch.exp(P[l][n])).cpu().numpy())
            for x in AT + FF:
                if "d_" + x not in P[l]:
                    continue
                (C, R), ty = A.t[nm(l, x)][0][:2], A.t[nm(l, x)][1]
                k = torch.exp(P[l]["d_" + x] + P[l]["s_" + x][:, None]).cpu().numpy()
                b = A.raw(nm(l, x)).reshape(R, -1)
                if W[l, x].tr:
                    v = b[:, :2 * (C // 256)].copy().view(np.float16)
                    b[:, :2 * (C // 256)] = (v * k).astype(np.float16).view(np.uint8).reshape(R, -1)
                elif ty == 29:  # IQ1_M の倍率は、4つの16bitの上の4bitずつに分かれている
                    q = b.reshape(R, C // 256, 56)[:, :, 48:].copy().view(np.uint16)
                    d = (q[..., 0] >> 12) | ((q[..., 1] >> 8) & 0x00f0) | ((q[..., 2] >> 4) & 0x0f00) | (q[..., 3] & 0xf000)
                    d = (d.copy().view(np.float16) * k).astype(np.float16).view(np.uint16)
                    for i in range(4):
                        q[..., i] = (q[..., i] & 0x0fff) | (((d >> 4 * i) & 15) << 12)
                    b = b.reshape(R, C // 256, 56); b[:, :, 48:] = q.view(np.uint8)
                else:
                    by, a = TYPES[ty][2], F16.get(ty, 0)
                    b = b.reshape(R, C // 256, by)
                    m = 4 if ty == 10 else 2
                    v = b[:, :, a:a + m].copy().view(np.float16)
                    b[:, :, a:a + m] = (v * k[..., None]).astype(np.float16).view(np.uint8).reshape(R, C // 256, m)
                put_(nm(l, x), b)
    os.replace(t, o)
    say(f"できました: {o.name}")


if __name__ == "__main__":
    main()
