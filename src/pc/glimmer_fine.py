#!/usr/bin/env python3
"""「清書」用のファイルを作る (src/gpu/fine.c が読む)。GPU は今までどおり FFN の全部の部品をあらく計算する。CPU は、そのあと (次の層の注意を GPU が計算している間) に、
単語ごとに誤差が大きそうな数千個の部品だけ、GPU の重みに足りない分を読んで、答えのずれを直す。
 - gate と up: 元の重み − GPU の重み を 2bit に丸めたもの。丸めのずれを、まだ丸めていない列に回して、入力と掛けたときのずれを小さくする (GPTQ と同じやり方)
 - down: 2bit。出口の大きさの倍率 (post_ffw_norm) を掛けて、回転したもの
 - どちらも、GPU と同じ回転 (符号 → 128個ずつのアダマール変換) をかけた入力・出力で使う
部品の選び方: gate と up の誤差の大きさの平均から、部品ごとに出力の誤差を予想して、しきい値 (TR_K 個になるように決める) 以上のものを選ぶ。
RAM には、よく選ばれる順に並べて置く (CPU が、近い場所を続けて読めるように)。
そのうち、gate と up を直してみて、出力の直しが大きかった TR_P の割合だけ、down の行を読んで足す。
さらに、いつも大きく動く部品 (TR_EKEEP の割合) については、down の 元の重み − GPU の重み も 2bit で置いて、1語あたり TR_EK 個だけ、GPU の down の誤差も直す (TR_EK=0 なら置かない)。
TR_BASE=V170 TR_NAME=F170 TR_K=3300 (「,」で並べると、賢さの見積もりはそれぞれについて出す。ファイルに書くしきい値は、はじめのもの)。TR_KEEP=0.6: よく選ばれる6割の部品だけを RAM に置く。
TR_L0=20: 20層から後ろだけに清書をつける (TR_GPU0=11: GPU が FFN を計算する、はじめの層)
TR_QUICK=1: 速さと動作の確かめ用。手がかりは選ぶ用の文章だけで、gate と up は単純に丸める
TR_FROM=F170: gate・up・down の行は、前に作ったファイルのものを使う (時間のかかる丸めをしない)。しきい値と、down の誤差の分だけを作り直す
TR_FAST=1: 賢さの見積もりは、選ぶ用の文章だけで行う (採点用のほうの数字は意味がない)
TR_CHECK=1: 層ごとに、FFN の出力の誤差 (元のモデルの計算に対する割合) が、清書でどこまで減るかを見る
TR_NOW=1: 清書の分を、次の層の注意のあとではなく、FFN のすぐあとで足すときの計算にする (glimmer_same.py、glimmer_eval.py、glimmer_learn.py でも同じ)
できるもの: glimmer/llama-r/muse-fine-<名前>.bin、loop/fine-result.json"""
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_attr import open_
from glimmer_eval import load
import glimmer_lab as lab, glimmer_remake as rmk
from glimmer_ora import hadamard

BASE, NAME, KS = env("TR_BASE", "V170"), env("TR_NAME", "F170"), env("TR_K", "3300").split(",")  # うしろに g を付けると、直した部品の答えを、down の計算の前に GPU に返すときの見積もり (CPU は down の行を読まない)
L0, MORE, DAMP = int(env("TR_L0", "11")), int(env("TR_TOKENS", "60000")), float(env("TR_DAMP", "0.03"))
QUICK = env("TR_QUICK", "") == "1"
RA, RD = 64 + 1664 * 2, 1664  # 1つの部品: 前半 (倍率 (gate, up, down) と空き、gate と up の 2bit の行) と、後半 (down の 2bit の行)
PD, KP = float(env("TR_P", "0.5")), float(env("TR_KEEP", "0.6"))
EK, EKP, FROM, NOW = int(env("TR_EK", "0")), float(env("TR_EKEEP", "0.2")), env("TR_FROM", ""), env("TR_NOW", "0") == "1"
up4 = lambda x: (x + 4095) // 4096 * 4096


def layout(nr, ne=0, old=False):  # 層ごとの並び: cst と freq と te、perm と ix、前半の行、後半の行、down の足りない分の行 (src/fine/fine.c と同じ)。old: 前の形式 (te と ix と、足りない分の行がない)
    a = up4(nr * (12 if old else 16)); b = a + up4(nr * (2 if old else 4)); c = b + up4(nr * RA); d = c + up4(nr * RD); return a, b, c, d, d + up4(ne * RD)
FILE, RES = G / "llama-r" / f"muse-fine-{NAME}.bin", ROOT / "loop" / "fine-result.json"
had = lab.had


def factor(H):
    """入力の関係 H (回転ずみ) から、ずれを回すときの係数。大きく動く列 (128個ごと) から順に丸める"""
    d = H.diagonal().view(-1, 128).mean(1); p = (d.argsort(descending=True)[:, None] * 128 + torch.arange(128, device=DEV)).reshape(-1); A = H[p][:, p]; A.diagonal().add_(DAMP * float(H.diagonal().mean()))
    return p, torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(A)), upper=True)


def two(X):  # 行ごとの倍率つきの 2bit (-1.5 -0.5 0.5 1.5)。返り値: 0〜3、倍率
    r, best = X.pow(2).mean(1).sqrt(), None
    for k in range(12):
        s = r * (.8 + .5 * k / 11); q = (X / s[:, None] + 1.5).round().clamp(0, 3); v = q - 1.5; a, b = (v * X).sum(1), (v * v).sum(1); e = -a * a / b; o = (e, a / b, q.to(torch.uint8))
        best = o if best is None else (torch.minimum(e, best[0]), torch.where(e < best[0], o[1], best[1]), torch.where((e < best[0])[:, None], o[2], best[2]))
    return best[2], best[1]


def gq(W, fac):
    """行ごとの倍率つきの 2bit に丸める。丸めのずれは、まだ丸めていない列に回す。返り値: 0〜3、倍率"""
    p, U = fac; s = two(W)[1]; W = W[:, p].contiguous(); Q = torch.empty(W.shape, dtype=torch.uint8, device=DEV); n = W.shape[1]
    for i in range(0, n, 128):
        w, Er, u = W[:, i:i + 128].clone(), torch.empty((len(W), 128), device=DEV), U[i:i + 128, i:i + 128]
        for c in range(128):
            q = (w[:, c] / s + 1.5).round().clamp(0, 3); Q[:, i + c] = q; e = (w[:, c] - (q - 1.5) * s) / u[c, c]; Er[:, c] = e
            if c < 127:
                w[:, c + 1:] -= e[:, None] * u[c, c + 1:]
        if i + 128 < n:
            W[:, i + 128:] -= Er @ U[i:i + 128, i + 128:]
    R = torch.empty_like(Q); R[:, p] = Q; return R, s


def bits2(q):  # 128個ごとに32バイト。32k+b 番目の重み → b バイト目の 2k bit 目
    v = q.view(len(q), -1, 4, 32); return (v[:, :, 0] | v[:, :, 1] << 2 | v[:, :, 2] << 4 | v[:, :, 3] << 6).reshape(len(q), -1)


def open2(b):
    b = b.reshape(len(b), 52, 32); return torch.stack([b >> 2 * j & 3 for j in range(4)], 2).view(len(b), E)


class Fine:
    """1層分の計算 (src/gpu/fine.c と同じ)"""

    def __init__(self, c):
        self.c = c; pm = lambda q: (q.float() - 1.5).to(BF); self.g, self.u, self.d = pm(c["qg"]), pm(c["qu"]), ((c["qd"].float() - 1.5) * c["td"][:, None]).T.to(BF); self.e = ((c["qe"].float() - 1.5) * c["te"][:, None]).T.to(BF) if "qe" in c else None

    def score(self, a, u):  # 予想した誤差の大きさの2乗
        s = torch.sigmoid(a); return ((s + a * s * (1 - s)) * u) ** 2 * self.c["ca"] + F.silu(a) ** 2 * self.c["cu"]

    def diff(self, y, a, u):  # gate と up を直したときの、部品の出力の変わり方
        c = self.c; q = (had(y * rmk.SG[E], 1) / c["dy"]).round().clamp(-127, 127); a1 = a + lin(q, self.g) * (c["tg"] * c["dy"]); u1 = u + lin(q, self.u) * (c["tu"] * c["dy"]); return F.silu(a1) * u1 - F.silu(a) * u

    def run(self, y, a, u, tau, cut, cut2=None):
        """y: FFN の入力、a と u: GPU の gate と up の答え。返り値: down の出力を大きさ 1 にそろえる前の単位での直し (post_ffw_norm を掛けたあと)"""
        m = self.score(a, u) >= tau; d = self.diff(y, a, u) * m; r = (d * self.c["td"]).abs() > cut; o = lin(d * r, self.d)
        if self.e is not None:  # GPU の down の誤差の分
            h = (F.silu(a) * u + d) * m; h = h * ((h * self.c["te"]).abs() > (self.c["cut2"] if cut2 is None else cut2)); o = o + lin(h, self.e); self.n2 = float((h != 0).sum())
        return had(o, 1) * rmk.SG[E], m, r


class Load:
    """できたファイルを読んで、PyTorch で同じ計算をする (glimmer_same.py で、本物の答えとくらべるため)"""

    def __init__(self, name):
        self.f = open(G / "llama-r" / f"muse-fine-{name}.bin", "rb"); h = self.f.read(4096); assert h[:8] in (b"MUSEFIN3", b"MUSEFIN4"), h[:8]; self.t, self.old = {}, h[:8] == b"MUSEFIN3"; lab.HAD = hadamard(DEV); rmk.signs()
        for i in range(struct.unpack_from("<I", h, 8)[0]):
            l, tau, dy, cut, nr, ne, at = struct.unpack_from("<IfffIIQ", h, 64 + (32 if self.old else 48) * i); self.t[l] = (tau, dy, cut, nr, at, ne, 0. if self.old else struct.unpack_from("<f", h, 64 + 48 * i + 32)[0])

    def load(self, l):
        tau, dy, cut, nr, at, ne, cut2 = self.t[l]; o = layout(nr, ne, self.old); rd = lambda a, n, t: torch.from_numpy(np.frombuffer((self.f.seek(at + a), self.f.read(n))[1], t).copy()); cst = rd(0, nr * 8, "<f4").view(nr, 2).to(DEV); pm = torch.from_numpy(rd(o[0], nr * 2, "<i2").numpy().view(np.uint16).astype(np.int64)).to(DEV)
        a, d = rd(o[1], nr * RA, np.uint8).view(nr, RA).to(DEV), rd(o[2], nr * RD, np.uint8).view(nr, RD).to(DEV); sc = a[:, :12].contiguous().view(torch.float32); c = {"dy": dy, **{k: torch.zeros(NF, device=DEV).index_copy_(0, pm, v) for k, v in (("ca", cst[:, 0]), ("cu", cst[:, 1]), ("tg", sc[:, 0]), ("tu", sc[:, 1]), ("td", sc[:, 2]))}}
        for k, b in (("qg", a[:, 64:1728]), ("qu", a[:, 1728:3392]), ("qd", d)):
            c[k] = torch.full((NF, E), 1, dtype=torch.uint8, device=DEV); c[k][pm] = open2(b)
        if ne:
            ix = rd(o[0] + nr * 2, nr * 2, "<i2").to(DEV).long(); q = ix >= 0; c["te"] = torch.zeros(NF, device=DEV).index_copy_(0, pm, rd(nr * 12, nr * 4, "<f4").to(DEV)); c["cut2"] = cut2; c["qe"] = torch.full((NF, E), 1, dtype=torch.uint8, device=DEV); c["qe"][pm[q]] = open2(rd(o[3], ne * RD, np.uint8).view(ne, RD).to(DEV))[ix[q]]
        return Fine(c), tau, cut


def ffn2(f, x, g, w, gain=1.):
    """「清書」つきの FFN。f: Load.load の返り値。返り値: GPU の答えを足した x、清書の分 (次の層の注意のあとで足す)、選んだ部品の数"""
    o, c, n = [], [], 0.
    for y in (rms(x) * g["ffn_norm"]).view(-1, E).split(1024):
        a, u = lin(y, w["ffn_gate"]), lin(y, w["ffn_up"]); v = lin(F.silu(a) * u, w["ffn_down"]); rr = torch.rsqrt((v ** 2).mean(-1, keepdim=True) + 1e-8); d, m, _ = f[0].run(y, a, u, f[1] * gain, f[2]); o.append(v * rr * g["post_ffw_norm"]); c.append(d * rr); n += float(m.sum())
    return x + torch.cat(o).view(x.shape), torch.cat(c).view(x.shape), n


class Clean(torch.autograd.Function):
    """倍率の学習 (glimmer_learn.py) で使う「清書」。Fine.run と同じ計算で、後ろ向きの計算もできる。RAM に置く部品の分だけを扱う。
    覚えておく量を減らすため、途中の値は後ろ向きのときに計算しなおす。部品の選び方と、入力の丸めは、そのまま通す"""

    @staticmethod
    def pack(f, l):  # f: Load。返り値: その層の中身
        tau, dy, cut, nr, at, ne, cut2 = f.t[l]; o = layout(nr, ne, f.old)
        with open(f.f.name, "rb", buffering=0) as h:
            h.seek(at); b = np.empty(o[4], np.uint8); m, g = memoryview(b), 0
            while g < len(b):
                g += h.readinto(m[g:g + (32 << 20)])
        return tau, dy, cut, nr, ne, cut2, o, torch.from_numpy(b)

    @staticmethod
    def open(q):
        tau, dy, cut, nr, ne, cut2, o, b = q; cst = b[:nr * 8].view(torch.float32).view(nr, 2).to(DEV); pm = torch.from_numpy(b[o[0]:o[0] + nr * 2].numpy().view(np.uint16).astype(np.int64)).to(DEV); a, d = b[o[1]:o[1] + nr * RA].view(nr, RA).to(DEV), b[o[2]:o[2] + nr * RD].view(nr, RD).to(DEV); sc = a[:, :12].contiguous().view(torch.float32)
        c = {"tau": tau, "cut": cut, "dy": dy, "pm": pm, "ca": cst[:, 0].contiguous(), "cu": cst[:, 1].contiguous(), "tg": sc[:, 0].contiguous(), "tu": sc[:, 1].contiguous(), "td": sc[:, 2].contiguous()}
        R_ = [("g", a[:, 64:1728]), ("u", a[:, 1728:3392]), ("d", d)]
        if ne:
            ix = b[o[0] + nr * 2:o[0] + nr * 4].view(torch.int16).to(DEV).long(); c["ei"] = torch.nonzero(ix >= 0)[:, 0]; c["te"] = b[nr * 12:nr * 16].view(torch.float32).to(DEV)[c["ei"]]; c["cut2"] = cut2; R_.append(("e", b[o[3]:o[3] + ne * RD].view(ne, RD).to(DEV)[ix[c["ei"]]]))
        for k, v in R_:
            w = torch.empty((len(v), E), dtype=BF, device=DEV)
            for i in range(0, len(v), 4096):
                w[i:i + 4096] = open2(v[i:i + 4096]).to(BF) - 1.5
            c[k] = w
        return c

    @staticmethod
    def scaled(c, p):  # p: 学習する倍率 (対数)。gate・up・down・down の誤差 の、行ごと
        return {**c, **{k: c[k] * torch.exp(v) for k, v in zip(("tg", "tu", "td", "te"), p) if v is not None}}

    @staticmethod
    def parts(c, y, a, u):  # y: 入力、a・u: GPU の答え (RAM に置く部品の分だけ)
        q = (had(y * rmk.SG[E], 1) / c["dy"]).round().clamp(-127, 127); rg, ru = lin(q, c["g"]) * (c["tg"] * c["dy"]), lin(q, c["u"]) * (c["tu"] * c["dy"]); a1, u1 = a + rg, u + ru; s0, s1 = F.silu(a), F.silu(a1); d = s1 * u1 - s0 * u; sg = torch.sigmoid(a); m = ((sg + a * sg * (1 - sg)) * u) ** 2 * c["ca"] + s0 ** 2 * c["cu"] >= c["tau"]; h = None
        if "e" in c:  # GPU の down の誤差の分
            i = c["ei"]; h = s1[:, i] * u1[:, i] * m[:, i]; h = h * ((h * c["te"]).abs() > c["cut2"])
        return a1, u1, s0, s1, rg, ru, d * (m & ((d * c["td"]).abs() > c["cut"])), h

    @staticmethod
    def forward(ctx, y, a, u, c, *p):
        ctx.n, c = len(p), Clean.scaled(c, p); ctx.s, o = (y.detach(), a.detach(), u.detach(), c), torch.empty_like(y)
        for i in range(0, len(y), 512):
            *_, d, h = Clean.parts(c, y[i:i + 512], a[i:i + 512][:, c["pm"]], u[i:i + 512][:, c["pm"]]); v = lin(d * c["td"], c["d"].T); o[i:i + 512] = had(v if h is None else v + lin(h * c["te"], c["e"].T), 1) * rmk.SG[E]
        return o

    @staticmethod
    def backward(ctx, g):
        y, a, u, c = ctx.s; gy, ga, gu, S = torch.empty_like(y), torch.zeros_like(a), torch.zeros_like(u), g.abs().amax().clamp_min(1e-30); gp = [0., 0., 0., 0.]; ds = lambda v: (lambda t: t * (1 + v * (1 - t)))(torch.sigmoid(v))
        for i in range(0, len(y), 512):
            a0, u0 = a[i:i + 512][:, c["pm"]], u[i:i + 512][:, c["pm"]]; a1, u1, s0, s1, rg, ru, d, h = Clean.parts(c, y[i:i + 512], a0, u0); q = had(g[i:i + 512] / S * rmk.SG[E], 1); gd = lin(q, c["d"]) * c["td"] * (d != 0); g1 = gd if h is None else gd.index_add(1, c["ei"], lin(q, c["e"]) * c["te"] * (h != 0)); A, U = g1 * ds(a1) * u1, g1 * s1
            if ctx.n:  # 倍率 (対数) の傾き
                gp[0], gp[1], gp[2] = gp[0] + (A * rg).sum(0) * S, gp[1] + (U * ru).sum(0) * S, gp[2] + (gd * d).sum(0) * S
                if h is not None:
                    gp[3] = gp[3] + (lin(q, c["e"]) * c["te"] * h).sum(0) * S
            gy[i:i + 512] = had(lin(A * c["tg"], c["g"].T) + lin(U * c["tu"], c["u"].T), 1) * rmk.SG[E] * S; ga[i:i + 512].index_add_(1, c["pm"], (A - gd * ds(a0) * u0) * S); gu[i:i + 512].index_add_(1, c["pm"], (U - gd * s0) * S)
        return (gy, ga, gu, None, *(gp[k] if torch.is_tensor(gp[k]) else None for k in range(ctx.n)))

    @staticmethod
    def write(src, dst, P):
        """学習した倍率 P[層] = (gate, up, down, down の誤差) の対数を掛けた、新しいファイルを書く"""
        f, o = Load(src), G / "llama-r" / f"muse-fine-{dst}.bin"; import shutil; shutil.copyfile(f.f.name, str(o) + ".part")
        with open(str(o) + ".part", "r+b") as h:
            for l, p in P.items():
                tau, dy, cut, nr, at, ne, cut2 = f.t[l]; a = layout(nr, ne, f.old); q = Clean.pack(f, l)[-1]; ra = q[a[1]:a[1] + nr * RA].view(nr, RA); sc = ra[:, :12].contiguous().view(torch.float32) * torch.exp(torch.stack([v.cpu() for v in p[:3]], 1)); ra[:, :12] = sc.contiguous().view(torch.uint8).view(nr, 12)
                h.seek(at + a[1]); h.write(memoryview(ra.contiguous().numpy()).cast("B"))
                if ne and p[3] is not None:
                    te = q[nr * 12:nr * 16].view(torch.float32).clone(); i = torch.nonzero(q[a[0] + nr * 2:a[0] + nr * 4].view(torch.int16) >= 0)[:, 0]; te[i] *= torch.exp(p[3].cpu()); h.seek(at + nr * 12); h.write(memoryview(te.numpy()).cast("B"))
        os.replace(str(o) + ".part", o); return o


def make(l, H, T8, A, g, ys):
    """H: 回転した入力の関係。ys: 入力の見本"""
    nm = lambda x: f"blk.{l}.{x}.weight"; SG, pn = rmk.SG[E], g["post_ffw_norm"]; fac = None if QUICK else factor(H); c, r = {}, {}; t = had(ys[:4096] * SG, 1)
    for x, k in (("ffn_gate", "g"), ("ffn_up", "u")):
        d = had((T8.w(nm(x)).float() - load(A, nm(x)).float()) * SG, 1); var_ = lambda q: ((q @ H) * q).sum(1) if H is not None else ((t @ q.T) ** 2).mean(0); v0 = var_(d); q, s = two(d) if QUICK else gq(d, fac); e = d - (q.float() - 1.5) * s[:, None]; v1 = var_(e)
        c.update({"q" + k: q, "t" + k: s, "v" + k: v0}); r[x] = [round(float(v0.mean()), 5), round(float(v1.mean() / v0.mean()), 4)]; del d, e, q; free()
    d = (T8.w(nm("ffn_down")).float() * pn[:, None]).T.contiguous(); dwn = (d ** 2).sum(1); d = had(d * SG, 1); q, t = two(d); r["ffn_down"] = round(float((((q.float() - 1.5) * t[:, None] - d) ** 2).sum() / (d ** 2).sum()), 4); c.update(qd=q, td=t); del d
    t = had(ys * SG, 1).abs(); c["dy"] = float(torch.quantile(t.view(-1)[:: max(1, t.numel() // 4000000)], .99999)) / 120; c["ca"], c["cu"] = dwn * c.pop("vg"), dwn * c.pop("vu"); free(); return c, r


def main():
    begin(); lab.HAD = hadamard(DEV); rmk.signs(); from glimmer_calib import mix
    z = np.load(DATA); keep, tiny = z["keep"], int(env("V2_TEST", "0")) > 0; ev, val = Docs(z, "ev", pick=np.array([0, 1, 20, 21]) if tiny or env("TR_FAST", "") == "1" else None), Docs(z, "val", pick=np.array([0, 9]) if tiny else None)
    cal = [Docs(z, "val", pick=np.array([0, 9]) if tiny else None)] if QUICK or FROM else [Docs(z, "cal", pick=np.arange(4) if tiny else None)] + mix(MORE, 1, tiny); T8, A = Gguf(Q8), open_(BASE, Gguf(Q8)); SG = rmk.SG[E]
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep)); uni = np.unique(np.concatenate([d.ids.ravel() for d in (ev, val, *cal)])); small = A.t["token_embd.weight"][0][1] == len(keep)
    tab = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni); XC, XS = [d.embed(tab) for d in cal], {k: [d.embed(tab) for d in (val, ev)] for k in KS}; del tab; free()
    nm, t0, LS, late, info = (lambda l, x: f"blk.{l}.{x}.weight"), time.time(), list(range(L0, LAYERS)), {}, []
    say(f"{NAME}: {BASE} の「清書」のファイルを作ります ({LS[0]}〜{LS[-1]}層、手がかり {sum(int(d.n.sum()) for d in cal)}語、1語あたり {KS}個)"); PART = Path(str(FILE) + ".part")
    at0 = 4096; NR = int(round(NF * KP / 256)) * 256; LY = layout(NR, int(round(NF * EKP / 256)) * 256 if EK else 0); step = LY[4]; hd = bytearray(4096); struct.pack_into("<8s5I", hd, 0, b"MUSEFIN4", len(LS), E, NF, RA + RD, int(env("TR_GPU0", "11")))
    f = open(PART, "wb"); f.truncate(at0 + step * len(LS)); FL = Load(FROM) if FROM else None
    for i, l in enumerate(range(LAYERS)):
        g, w = norms(A, l), {x: load(A, nm(l, x)) for x in AT}
        for X in XC:
            for k in range(len(X)):
                X[k] = att(X[k].to(DEV).float(), g, w).to(BF).to("cpu")
        for s in KS:
            for q, X in enumerate(XS[s]):
                for k in range(len(X)):
                    X[k] = (att(X[k].to(DEV).float(), g, w) + (late.pop((s, q, k)).to(DEV).float() if (s, q, k) in late else 0)).to(BF).to("cpu")
        del w; free(); w = {x: load(A, nm(l, x)).to(BF) for x in FF}; yf = lambda x: rms(x) * g["ffn_norm"]; fi = None
        if l in LS:
            H, n, smp = None if QUICK or FL else torch.zeros((E, E), device=DEV), 0, []
            for D, X in zip(cal, XC):
                for k in range(len(X)):
                    y = had(yf(X[k].to(DEV))[D.use(k)] * SG, 1); n += len(y); smp.append(y if QUICK or FL else y[n % 23::23])
                    if H is not None:
                        H.addmm_(y.T, y)
            H = None if H is None else H / n; ys = torch.cat(smp); del smp; ys = had(ys[torch.randperm(len(ys), generator=torch.Generator().manual_seed(l))[:6000].to(DEV)] if FL else ys, 1) * SG
            if FL:
                c = FL.load(l)[0].c; c.pop("qe", 0); r = {"ffn_gate": [0, 0], "ffn_up": [0, 0], "ffn_down": 0}
            else:
                c, r = make(l, H, T8, A, g, ys)
            del H; free()
            if EK:  # down の、GPU の重みに足りない分
                d = had(((T8.w(nm(l, "ffn_down")).float() - w["ffn_down"].float()) * g["post_ffw_norm"][:, None]).T.contiguous() * SG, 1); c["qe"], c["te"] = two(d); c["cut2"] = 0.; r["誤差"] = round(float((((c["qe"].float() - 1.5) * c["te"][:, None] - d) ** 2).sum() / (d ** 2).sum()), 4); del d; free()
            fi = Fine(c)
            au = [(v, lin(v, w["ffn_gate"]), lin(v, w["ffn_up"])) for v in ys[:3000].split(512)]; sc = torch.cat([fi.score(a_, u_).float() for _, a_, u_ in au]); nk = lambda k: int(k.rstrip("g")); kth = lambda v, k: float(torch.topk(v.view(-1).cpu(), max(1, int(len(sc) * k)))[0][-1]); v = (sc * (sc >= kth(sc, nk(KS[0])))).sum(0); keep_ = v.argsort(descending=True)[:NR]; z_ = torch.zeros(NF, device=DEV); z_[keep_] = 1; c["ca"] *= z_; c["cu"] *= z_; sc *= z_  # 選ばれたときの誤差の合計が小さい部品は、RAM に置かない
            tau = {k: kth(sc, nk(k)) for k in KS}; fq = (sc >= tau[KS[0]]).float().mean(0); keep_ = keep_[fq[keep_].argsort(descending=True)]; df = torch.cat([(fi.diff(*x) * c["td"]).abs() for x in au]); cut = {k: kth(df * (sc >= tau[k]), nk(k) * PD) if PD < 1 else 0. for k in KS}; NE, ek = 0, None
            if EK:
                q = torch.cat([((fi.diff(*x) + F.silu(x[1]) * x[2]) * c["te"]).abs() for x in au]) * (sc >= tau[KS[0]]); ek = (q ** 2 * (q >= kth(q, EK))).sum(0).argsort(descending=True)[:int(round(NF * EKP / 256)) * 256]; NE = len(ek); z_ = torch.zeros(NF, device=DEV); z_[ek] = 1; z_ *= (c["ca"] + c["cu"] > 0); c["te"] *= z_; c["cut2"] = max(kth(q * z_, EK), 1e-20); fi = None; fi = Fine(c); del q
            del sc, df
            if env("TR_CHECK", "") == "1":
                w8, pn, S = {x: T8.w(nm(l, x)).to(BF) for x in FF}, g["post_ffw_norm"], np.zeros(8); D, D8 = w["ffn_down"], w8["ffn_down"]
                for y, a_, u_ in au:
                    h, h8 = F.silu(a_) * u_, mid(y, w8); o8, o0 = lin(h8, D8) * pn, lin(h, D) * pn; n8 = (o8 ** 2).sum(-1, keepdim=True); e_ = lambda o: float(((o - o8) ** 2 / n8).sum()); q, m, _ = fi.run(y, a_, u_, tau[KS[0]], cut[KS[0]]); hm = h * ~m
                    S += np.array([len(y), e_(o0), e_(o0 + q), e_(lin(h8, D) * pn), e_(lin(h, D8) * pn), e_(lin(hm + h8 * m, D) * pn), e_(lin(hm, D) * pn + lin(h8 * m, D8) * pn), float((((h8 * m) ** 2).sum(-1) / (h8 ** 2).sum(-1)).sum())])
                r["誤差の内訳"] = J_ = dict(zip(("今", "清書", "gate・up を全部直す", "down を全部直す", "選んだ部品の gate・up を直す", "選んだ部品を全部直す", "選んだ部品の大きさ"), (100 * S[1:] / S[0]).round(2).tolist())); say(f"  {l}層 出力の誤差 " + " ".join(f"{k} {v}%" for k, v in J_.items())); del w8, D, D8; free()
            del au
            j = LS.index(l); off = at0 + step * j; struct.pack_into("<IfffIIQf", hd, 64 + 48 * j, l, tau[KS[0]], c["dy"], cut[KS[0]], NR, NE, off, c.get("cut2", 0.)); ra = np.zeros((NR, RA), np.uint8); ra[:, :12] = torch.stack((c["tg"], c["tu"], c["td"]), 1)[keep_].cpu().numpy().astype("<f4").view(np.uint8).reshape(NR, 12)
            for a, x in ((64, "qg"), (1728, "qu")):
                ra[:, a:a + 1664] = bits2(c[x][keep_]).cpu().numpy()
            for a, x in ((0, torch.stack((c["ca"], c["cu"]), 1)[keep_].cpu().numpy().astype("<f4")), (NR * 8, fq[keep_].cpu().numpy().astype("<f4")), (LY[0], keep_.cpu().numpy().astype("<u2")), (LY[1], ra), (LY[2], bits2(c["qd"][keep_]).cpu().numpy())) + (((NR * 12, c["te"][keep_].cpu().numpy().astype("<f4")), (LY[3], bits2(c["qe"][ek]).cpu().numpy())) if EK else ()) + ((LY[0] + NR * 2, torch.full((NF,), -1, dtype=torch.int16, device=DEV).index_copy_(0, ek, torch.arange(NE, device=DEV, dtype=torch.int16))[keep_].cpu().numpy() if EK else np.full(NR, -1, "<i2")),):
                f.seek(off + a); f.write(memoryview(np.ascontiguousarray(x)).cast("B"))
            info.append({"層": l, "しきい値": tau, "down を読むしきい値": cut, **r}); cn = {k: [0., 0., 0, 0.] for k in KS}
        for X in XC:
            for k in range(len(X)):
                X[k] = ffn(X[k].to(DEV).float(), g, w).to(BF).to("cpu")
        for s in KS:
            for q, X in enumerate(XS[s]):
                for k in range(len(X)):
                    x = X[k].to(DEV).float()
                    if fi is None:
                        X[k] = ffn(x, g, w).to(BF).to("cpu"); continue
                    o, c_ = [], []
                    for y in yf(x).view(-1, E).split(1024):
                        a, u = lin(y, w["ffn_gate"]), lin(y, w["ffn_up"])
                        if s[-1] == "g":
                            m = fi.score(a, u) >= tau[s]; v = lin(F.silu(a) * u + fi.diff(y, a, u) * m, w["ffn_down"]); v = v * torch.rsqrt((v ** 2).mean(-1, keepdim=True) + 1e-8) * g["post_ffw_norm"]; o.append(v); c_.append(torch.zeros_like(v)); cn[s][0] += float(m.sum()); cn[s][2] += len(y); continue
                        v = lin(F.silu(a) * u, w["ffn_down"]); rr = torch.rsqrt((v ** 2).mean(-1, keepdim=True) + 1e-8); d, m, m2 = fi.run(y, a, u, tau[s], cut[s]); o.append(v * rr * g["post_ffw_norm"]); c_.append(d * rr); cn[s][0] += float(m.sum()); cn[s][1] += float(m2.sum()); cn[s][2] += len(y); cn[s][3] += getattr(fi, "n2", 0.)
                    o, c_ = torch.cat(o).view(x.shape), torch.cat(c_).view(x.shape)
                    if l == LAYERS - 1 or NOW:
                        X[k] = (x + o + c_).to(BF).to("cpu")
                    else:
                        X[k] = (x + o).to(BF).to("cpu"); late[s, q, k] = c_.to(BF).to("cpu")
        if fi is not None:
            say(f"  {l}層 gate のずれ {r['ffn_gate'][0]}→{r['ffn_gate'][1]:.1%} up {r['ffn_up'][0]}→{r['ffn_up'][1]:.1%} down 2bit {r['ffn_down']:.1%}  選んだ数 " + " ".join(f"{k}:{a / n_:.0f}→{b / n_:.0f}" + (f"、down の誤差 {e / n_:.0f} (2bit {r['誤差']:.1%})" if EK else "") for k, (a, b, n_, e) in cn.items()) + f"  ({time.time() - t0:.0f}秒、{vram()})"); del c, fi
        del w; free()
    f.seek(0); f.write(hd); f.close(); os.replace(PART, FILE)
    T = torch.load(OUT / "teacher.pt") if not tiny else {"val": XS[KS[0]][0], "ev": XS[KS[0]][1]}
    if env("TR_FAST", "") == "1" and not tiny:  # 急ぐときは、選ぶ用の文章だけで見る
        T["ev"] = [x.clone() for x in XS[KS[0]][1]]
    O, on, new = head(T8, keep), T8.w("output_norm.weight"), A.w("output_norm.weight"); J = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    for s in KS:
        a, b = (score(D, X, T[q], on, O, new, pos) for D, X, q in zip((val, ev), XS[s], ("val", "ev"))); J[f"{NAME}|{s}"] = {"選ぶ用": a.tolist(), "文章ごと": b.tolist(), "日本語か": ev.ja.tolist()}; say(f"{NAME} 1語あたり {s}個: 選ぶ用のずれ {a[:, 0].mean():.4f}  採点用 {show(b, ev.ja)}")
    J[f"{NAME}|層"] = info; put(RES, json.dumps(J, ensure_ascii=False)); say(f"できました: {FILE.name} {FILE.stat().st_size / 1e9:.2f}GB ({(time.time() - t0) / 60:.0f}分)")


if __name__ == "__main__":
    main()
