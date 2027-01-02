#!/usr/bin/env python3
"""V160: 今のモデル (TR_BASE) から出発して、計画 (loop/TR_PLAN) にある重みだけを、元の重みから圧縮し直す。
 - 注意の q・gate・o は、入力側を 128個ずつのアダマール変換で混ぜてから、うちのトレリスで圧縮する。k と v はふつうの 4〜5bit
 - bit は 1.5625 (8段)、2.0625 (16段)、3.125 (1.5625 を2枚重ねる)。計画の "keep" は、今の重みのまま
 - 前の層までの新しい重みを通った入力に合わせて、1層ずつ順番に作る。手がかりの文章は 日本語・英語・コード
途中で止めても、次に起動すると、できている重みを使って続きから始まる。できた重みは glimmer/v2/名前/ に置く。最後に、元のモデルとのずれを測る。
TR_GRAD=g1: FFN の行ごとの「答えへの効き方」(glimmer_grad.py) を、行の重さ (TR_ROW 乗) と、手がかりの単語の重さ (TR_TOK 乗) に使う。
TR_TOKENS=220000: 手がかりに、学習用の文章をこの語数だけ足す。TR_FRESH=1: 学習した正規化の倍率も使わず、元のものに戻す。
計画の bit に "t24" と書くと、部品を大事な順に並べ、全部を 1.5625bit にして、大事な 24×256個だけ2枚目を重ねる。"""
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_eval import find, load
from glimmer_lab import Mod, had, rot_h
import glimmer_lab as lab
import glimmer_make as gm
from glimmer_ora import hadamard

NAME, BASE = env("TR_NAME", "V160"), env("TR_BASE", "V141")
DIR, RES = OUT / NAME, ROOT / "loop" / "remake-result.json"
GA, GF = float(env("TR_GA", "0.5")), float(env("TR_GAMMA", "0.5"))  # 大きな成分への偏り: 注意、FFN
CARRY = {1.5625: float(env("TR_C15", "1")), 3.125: float(env("TR_C30", "0.5")), 3.0625: float(env("TR_C30", "0.5")), 2.0625: float(env("TR_C20", "0"))}  # 学習した倍率をどれだけ引き継ぐか
E0, E1 = [v * 1.6805 / 126 for v in (17, 37, 65, 126)], [v * 1.6976 / 127 for v in (8, 40, 67, 127)]  # 1.5bit の段 (偶数行、奇数行)。GPU で使う int8 の段とぴったり同じ
RHO = float(env("TR_RHO", "0"))  # 2枚目の倍率 ÷ 1枚目の倍率 (0 なら別々に決める。GPU では、2つを 16bit に詰めて置く)
SWEEP = int(env("TR_SWEEP", "1"))  # 見直しの回数 (down は、2以上のときだけ見直す。1回では変わらなかった)
ST = {1.5625: (1.5,), 2.0625: (2,), 3.125: (1.5, 1.5), 3.0625: (1.5, 1.5)}
JOINT = env("TR_JOINT", "1") == "1"  # 2枚重ねは、2枚いっしょに選ぶ (src/gpu/enc8.cu)。1枚ずつ順番に選ぶと、前の列の誤差の打ち消しが1枚ぶんの粗さでしか働かず、誤差がずっと大きい
SEED = env("TR_SEED", "")  # 前に作ったフォルダ。同じ bit の重みは、作り直さずにもらう (2枚重ねは、いっしょに選んだものだけ)。学習したフォルダなら、正規化の倍率と、作り直す重みに掛ける倍率ももらう
KQ = {"q2_K": 10, "q3_K": 11}  # CPU で計算する層の FFN (回転しない)
ROTF = env("TR_ROTF", "") == "1"  # FFN と k・v も、入力側を回転してから圧縮する (GPU では、入力を int8 にするときに一緒に回転する)
GRAD, ROW, TOKW, MORE = env("TR_GRAD", ""), float(env("TR_ROW", "1")), float(env("TR_TOK", "0.5")), int(env("TR_TOKENS", "0"))
RD = tuple(float(v) for v in env("TR_RIDGE", "0.1,0.2").split(","))  # down の、ならし方


class Enc:
    def __init__(self):
        self.e4 = gm.Encoder()
        self.L6 = torch.tensor([-v for v in E0[::-1]] + E0 + [-v for v in E1[::-1]] + E1, device=DEV)
        if CUDA:
            self.m = Mod(ROOT / "loop" / "v160-enc7.cubin"); self.f = self.m.fn("enc6")
            if JOINT and (ROOT / "loop" / "enc8.cubin").exists():
                self.m8 = Mod(ROOT / "loop" / "enc8.cubin"); self.f8 = self.m8.fn("enc8")
        else:
            self.lib = ctypes.CDLL(os.environ["TR_EMU6"]); self.lib8 = ctypes.CDLL(os.environ["TR_EMU8"]) if "TR_EMU8" in os.environ else None

    def run(self, r, W, Fb, M, D, sc, own, Er, wt=None):
        if r == 2:
            return self.e4.run(W, Fb, M, D, sc, own, Er, wt)
        R, ms = len(W), (W ** 2).mean(1) + 1e-30; q = 1 / ms if wt is None else wt
        q = (q.view(-1, 256) / (q * ms).view(-1, 256).mean(1, True).clamp_min(1e-30)).view(-1).contiguous()
        if not CUDA:
            p = [ctypes.c_void_p(t.data_ptr()) for t in (W, Fb, M, D, self.L6, sc, own, Er, q)]
            self.lib.enc6_rows(p[0], p[1], R, *p[2:], 2); return
        t = torch.empty((2, R, 256), device=DEV), torch.empty((R, 256), dtype=torch.uint8, device=DEV)
        self.m.go(self.f, (R // 256, 1, 1), (256, 1, 1), 0, [W, Fb, M, D, self.L6, sc, own, Er, t[0][0], t[0][1], t[1], q, 2])
        torch.cuda.synchronize()

    def run2(self, W, Fb, M, D, s1, s2, o1, o2, Er, wt=None):
        """1組 (行×256) を、2枚いっしょに選ぶ"""
        R, ms = len(W), (W ** 2).mean(1) + 1e-30; q = 1 / ms if wt is None else wt
        q = (q.view(-1, 256) / (q * ms).view(-1, 256).mean(1, True).clamp_min(1e-30)).view(-1).contiguous(); r1, r2 = ctypes.c_float(1.02), ctypes.c_float(.55)
        if not CUDA:
            p = [ctypes.c_void_p(t.data_ptr()) for t in (W, Fb, M, D, self.L6, s1, s2, o1, o2, Er, q)]
            self.lib8.enc8_rows(p[0], p[1], R, *p[2:], r1, r2, 2); return
        t, u = torch.empty((3, R, 256), device=DEV), torch.empty((2, R, 256), dtype=torch.uint8, device=DEV)
        self.m8.go(self.f8, (R // 256, 1, 1), (256, 1, 1), 0, [W, Fb, M, D, self.L6, s1, s2, o1, o2, Er, t[0], t[1], t[2], u[0], u[1], q, r1, r2, 2])
        torch.cuda.synchronize()

    def encode(self, w, fc, rs, wt=None, top=0, H=None, sweep=None):
        """w: 行×列。fc: 逆順の H の分解 (gm.Fac)。rs: 重ねる段 (1.5 か 2)。wt: 行の重さ。top: 2枚目を、うしろの top×256列だけに重ねる (0 なら全部)。
        H: 見直しに使う逆順の H (なければ fc が持っているもの)。返り値: [(選んだビット, 倍率)…]、戻した重み。2枚目が一部だけのとき、2枚目の選びはその列の分だけ"""
        R, C = w.shape; B = C // 256
        assert R % 256 == 0 and C % 256 == 0 and fc.C == C
        Er = torch.empty((R, C), device=DEV); n2 = lambda i: top if i and top else B  # i 枚目の、列の組の数
        own = [torch.empty((n2(i), R, 256), dtype=torch.uint8, device=DEV) for i in range(len(rs))]; sc = [torch.zeros((n2(i), R), device=DEV) for i in range(len(rs))]

        def one(b, W, Fb, M, D, put=True):  # 1組 (256列) を、必要な枚数だけ重ねて圧縮する
            e, out = torch.empty((R, 256), device=DEV), []
            if JOINT and tuple(rs) == (1.5, 1.5) and not top:
                o1, o2, s1, s2 = (torch.empty((R, 256), dtype=torch.uint8, device=DEV) for _ in range(2)), None, torch.zeros(R, device=DEV), torch.zeros(R, device=DEV); o1, o2 = o1
                self.run2(W, Fb, M, D, s1, s2, o1, o2, e, wt); return e, [(0, b, o1, s1), (1, b, o2, s2)]
            for i, r in enumerate(rs):
                j = b - (B - n2(i))
                if j < 0:
                    break
                o, s = torch.empty((R, 256), dtype=torch.uint8, device=DEV), out[0][3] * RHO if i and RHO else torch.zeros(R, device=DEV)  # 2枚目の倍率は、1枚目の決まった倍 (GPU で1つの倍率だけ読めばよいように)
                self.run(r, W, Fb, M, D, s, o, e, wt); out.append((i, j, o, s)); W = -e
            return e, out
        for b in range(B):
            a = b * 256; M1, Mb, Db = fc.col(a)
            Fb = (Er[:, :a] @ M1).contiguous() if a else torch.zeros((R, 256), device=DEV)
            e, out = one(b, w[:, a:a + 256].contiguous(), Fb, Mb, Db); Er[:, a:a + 256] = e
            for i, j, o, t in out:
                own[i][j], sc[i][j] = o, t
            if CUDA and b % 8 == 7:
                torch.cuda.synchronize()
        n_sw = SWEEP if sweep is None else sweep
        if H is not None and n_sw:  # 19,968列のときは GPU メモリが足りないので、分解を手放してから H を置く
            fc.L = None; free()
        Hr = (H.to(DEV) if H is not None else fc.Hr) if n_sw else None
        for _ in range(n_sw if Hr is not None else 0):  # 見直し: ほかの列を全部決めたあとで、1組ずつ決め直し、良くなったときだけ取りかえる
            for b in range(B):
                s_ = slice(b * 256, b * 256 + 256); x0 = C - b * 256 - 256; Hb = Hr[x0:x0 + 256, x0:x0 + 256].flip(0, 1).contiguous()
                L = torch.linalg.cholesky(Hb.flip(0, 1)); d = L.diagonal().clone()
                M, D = (L / d).flip(0, 1).contiguous(), (d ** 2).flip(0).contiguous()
                old = Er[:, s_].contiguous(); g = Er @ Hr[:, x0:x0 + 256].flip(0, 1) - old @ Hb
                Fb = (torch.linalg.solve_triangular(M.T, g.T, upper=False).T / D).contiguous()
                e, out = one(b, w[:, s_].contiguous(), Fb, M, D)
                J = lambda x: ((((x @ Hb) * x).sum(1) + 2 * (x * g).sum(1)) * (1 if wt is None else wt)).view(-1, 256).sum(1)
                ok = (J(e) < J(old)).repeat_interleave(256)
                Er[:, s_] = torch.where(ok[:, None], e, old)
                for i, j, o, t in out:
                    own[i][j] = torch.where(ok[:, None], o, own[i][j]); sc[i][j] = torch.where(ok, t, sc[i][j])
        return list(zip(own, sc)), w + Er

    def undo(self, r, own, sc):
        """選んだビットと倍率 → 重み。GPU で読むときと同じ決まり (256行が1本の並び、はじめの前は0)。段の番号は、前の行のビットの XOR だけで決まる"""
        B, R, _ = own.shape; o = torch.empty((R, B * 256), device=DEV); n = R // 256
        up = lambda y, k: F.pad(y, (0, 0, k, 0))[:, :y.shape[1]]  # k 行 (組) 前
        for b in range(B):
            x = own[b].view(n, 256, 256)
            if r == 2:
                A, Q = x & 1, x >> 1
                a1, a3, a4, b2, b4 = up(A, 1), up(A, 3), up(A, 4), up(Q, 2), up(Q, 4)
                y = self.e4.L[(((Q ^ a1 ^ a4) << 3) | ((A ^ a4 ^ b4) << 2) | ((a1 ^ a3) << 1) | (b2 ^ a4)).long()]
            else:  # 2行で1組: 偶数行 A、奇数行 Q, C
                A, Q, C = x[:, 0::2], x[:, 1::2] & 1, x[:, 1::2] >> 1
                a1, a2, q1, q2, q3, c1, c2, c3 = up(A, 1), up(A, 2), up(Q, 1), up(Q, 2), up(Q, 3), up(C, 1), up(C, 2), up(C, 3)
                e = (q1 ^ c1 ^ c2 ^ a2 ^ q3) | (c1 ^ q2 ^ a2) << 1 | (A ^ c1 ^ a1 ^ q2 ^ c2 ^ c3) << 2
                f = (c1 ^ c2) | (Q ^ A ^ a1 ^ q2 ^ q3) << 1 | (C ^ a1 ^ q2 ^ a2 ^ q3) << 2
                y = torch.stack((self.L6[e.long()], self.L6[8 + f.long()]), 2).view(n, 256, 256)
            o[:, b * 256:b * 256 + 256] = y.reshape(R, 256) * sc[b][:, None]
        return o


def pack2(own):  # 2ビットずつ詰める (置いておく用)
    o = own.view(*own.shape[:-1], 64, 4)
    return (o[..., 0] | o[..., 1] << 2 | o[..., 2] << 4 | o[..., 3] << 6).cpu()


def unpack2(p):
    p = p.to(DEV)
    return torch.stack([p >> 2 * i & 3 for i in range(4)], -1).view(*p.shape[:-1], 256)


def kq(w, t, imp):  # ふつうの 2〜5bit (ggml)。行を分けて、CPU のスレッドで分担する
    w = w.cpu().contiguous(); R, C = w.shape; n = C // 256 * TYPES[t][2]; b = np.empty(R * n, np.uint8)
    f = LIB.ggml_quantize_chunk; f.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]; f.restype = ctypes.c_size_t
    i = imp.float().cpu().contiguous()
    with ThreadPoolExecutor(os.cpu_count() or 1) as ex:
        assert sum(ex.map(lambda a: f(t, w.data_ptr(), b.ctypes.data, a * C, min(256, R - a), C, i.data_ptr()), range(0, R, 256))) == len(b)
    return b


SG = {}


def signs():
    g = torch.Generator().manual_seed(7)
    for n in (E, 4096):
        SG[n] = (torch.randint(0, 2, (n,), generator=g).float() * 2 - 1).to(DEV)
    SG[NF] = (torch.randint(0, 2, (NF,), generator=torch.Generator().manual_seed(9)).float() * 2 - 1).to(DEV)


def reopen(enc, f, raw=False):
    """置いてある重み → ふつうの重み。raw: 並べかえと回転は戻さない"""
    q = torch.load(f, map_location="cpu") if not isinstance(f, dict) else f; w = None
    if "ggml" in q:
        w = decode(q["ggml"].numpy(), q["d"], q["t"])
    for r, (o, s) in zip(q.get("r", ()), q.get("s", ())):
        u = enc.undo(r, unpack2(o), s.to(DEV).float())
        if w is None:
            w = u
        else:  # 2枚目。一部だけのときは、うしろの行か列に足す
            w[len(w) - len(u):, w.shape[1] - u.shape[1]:] += u
        del u
    if raw:
        return w.to(BF)
    if q.get("rot"):
        w = had(w.float(), 1) * SG[w.shape[1]]
    if q.get("order") is not None:
        b = q["order"].to(DEV).long().argsort(); w = w[:, b] if w.shape[1] == NF else w[b]
    return w.to(BF)


class Patched(Gguf):
    """作り直した重みのフォルダ (glimmer/v2/名前) を、ふつうのモデルと同じように読む。フォルダにない重みは、もとのモデル (meta.json の base) のもの"""

    def __init__(self, folder, T8):
        m = folder / "meta.json"; m = json.loads(m.read_text(encoding="utf-8")) if m.exists() else {"base": env("TR_BASE", "V141"), "fresh": False}
        super().__init__(find(m["base"])); lab.HAD = hadamard(DEV); signs()
        self.take, self.dir, self.enc, self.src = {f.name for f in folder.glob("blk.*") if not f.name.endswith(".part")}, folder, Enc(), T8 if m["fresh"] else None; self.other = self
        self.no = {k: v.to(DEV) for k, v in torch.load(folder / m["norm"], map_location="cpu").items()} if m.get("norm") else {}  # 学習した正規化の倍率

    def w(self, nm):
        if nm in self.take:
            return reopen(self.enc, self.dir / nm)
        if nm in self.no:
            return self.no[nm]
        if self.src is not None and (nm == "output_norm.weight" or nm.split(".")[-2] in NORM):  # 学習する前の倍率に戻す
            return self.src.w(nm)
        return super().w(nm)


def rows_(enc, w, fc, rs, wt, top, **k):
    """gate と up: 行を大事でない順に並べたもの。うしろの top×256行だけ2枚重ねる"""
    c = len(w) - top * 256; f = lambda v, a, b: None if v is None else v[a:b].contiguous()
    (lo,), q0 = enc.encode(w[:c].contiguous(), fc, rs[:1], wt=f(wt, 0, c), **k); (h1, h2), q1 = enc.encode(w[c:].contiguous(), fc, rs, wt=f(wt, c, len(w)), **k)
    return [(torch.cat((lo[0], h1[0]), 1), torch.cat((lo[1], h1[1]), 1)), h2], torch.cat((q0, q1))


def main():
    begin()
    lab.HAD = hadamard(DEV); signs(); DIR.mkdir(exist_ok=True)
    PL = json.loads((ROOT / "loop" / env("TR_PLAN", "v160-plan.json")).read_text())
    enc, A, T8 = Enc(), Gguf(find(BASE)), Gguf(Q8)
    cf = OUT / (SEED if SEED and (OUT / SEED / "best.pt").exists() else BASE) / "best.pt"; CA = torch.load(cf, map_location="cpu") if cf.exists() and any(CARRY.values()) else {}
    GR = torch.load(next(p for p in (OUT / f"grad-{GRAD}.pt", Path(r"D:\MuseWorkspace\glimmer-old\to-hdd-0101\v2") / f"grad-{GRAD}.pt") if p.exists()), map_location="cpu") if GRAD else None
    z = np.load(DATA); keep = z["keep"]; tiny = int(env("V2_TEST", "0")) > 0
    cal, val, ev = Docs(z, "cal", pick=np.arange(4) if tiny else None), Docs(z, "val", pick=np.array([0, 9]) if tiny else None), Docs(z, "ev", pick=np.array([0, 1, 20, 21]) if tiny else None)
    cals = [cal]
    if MORE:
        from glimmer_calib import mix
        cals += mix(MORE, 1, tiny)
    nc = len(cals); sets = [val, ev, *cals]
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep)); fresh = env("TR_FRESH", "") == "1"  # 学習した正規化の倍率を使わず、元のものに戻す
    todo = [n for n, r in PL.items() if r != "keep"]; meta = {"base": BASE, "fresh": fresh, "plan": env("TR_PLAN", "v160-plan.json")}
    sm = json.loads((OUT / SEED / "meta.json").read_text(encoding="utf-8")) if SEED else {}; NO = {}
    if sm.get("norm"):  # 学習した正規化の倍率
        NO = {k: v.to(DEV) for k, v in torch.load(OUT / SEED / sm["norm"], map_location="cpu").items()}; meta["norm"] = "norm.pt"; save({k: v.cpu() for k, v in NO.items()}, DIR / "norm.pt")
    put(DIR / "meta.json", json.dumps(meta))
    say(f"{NAME}: {BASE} の {len(todo)}枚を、元の重みから作り直します。手がかり {sum(len(d.n) for d in cals)}本 {sum(int(d.n.sum()) for d in cals)}語、行の重さ {GRAD or 'なし'}、偏り 注意{GA} FFN{GF}、ならし{RD}、見直し{SWEEP}回")
    l0 = 0
    if SEED:
        sd = OUT / SEED; old = json.loads((ROOT / "loop" / sm["plan"]).read_text()); n = 0
        for x, r in PL.items():
            if r != "keep" and old.get(x) == r and (sd / x).exists() and not (DIR / x).exists() and (r not in (3.0625, 3.125) or torch.load(sd / x, map_location="cpu").get("joint")):
                try:
                    os.link(sd / x, DIR / x)
                except OSError:
                    save(torch.load(sd / x, map_location="cpu"), DIR / x)
                n += 1
        say(f"{SEED} から、そのまま使う重み {n}枚。作り直すのは {len(todo) - n}枚")
    if True:
        small = A.t["token_embd.weight"][0][1] == len(keep); uni = np.unique(np.concatenate([d.ids.ravel() for d in sets]))
        eq = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni)
        S = [d.embed(eq) for d in sets]; del eq; free()
    t_all = time.time(); XC = list(zip(cals, S[2:]))

    def put_(nm, parts, rs, rot, d, **k):  # 書き出す
        save(dict(r=rs, s=[(pack2(o), s.cpu().to(torch.float32)) for o, s in parts], rot=rot, d=d, joint=JOINT, **k), DIR / nm)
    for l in range(l0, LAYERS):
        t0, n_, g = time.time(), (lambda x: f"blk.{l}.{x}.weight"), norms(T8 if fresh else A, l)
        g.update({x: NO[n_(x)] for x in NORM if n_(x) in NO})
        rate = lambda x: PL.get(n_(x), "keep"); msg = []; num = lambda r: 1.5625 if isinstance(r, str) else r

        def done(x):
            return reopen(enc, DIR / n_(x)) if (DIR / n_(x)).exists() else None

        def tokw(xs, D, k):  # 手がかりの単語の重さ (答えによく効く単語を重く)。集めてあるのは、はじめの 123本だけ
            if GR is None or not TOKW or D is not cal or (l, xs[0]) not in GR["tok"]:
                return None
            i_, L_ = D.b[k]; a = torch.stack([GR["tok"][l, x][torch.from_numpy(i_), :L_].to(DEV)[D.use(k)].clamp_min(1e-20).log() for x in xs]).mean(0)
            return torch.exp(a * TOKW / 2)[:, None] / GR["mid"][l, xs[0]] ** (TOKW / 2)

        def moment(C, get, xs=None):  # 入力の関係 (単語あたりの平均)
            H, n = torch.zeros((C, C), device=DEV), 0
            for D, X in XC:
                for k in range(len(X)):
                    a = tokw(xs, D, k) if xs else None; i = 0
                    for y in get(X[k].to(DEV), D.use(k)):
                        y = y if a is None else y * a[i:i + len(y)]; i += len(y); H.addmm_(y.T, y); n += len(y)
            return H.div_(n)

        def rotated(xs, C, H, w):  # 回転してから圧縮する
            fc = None
            for x in xs:
                r = rate(x)
                if r == "keep":
                    w[x] = A.w(n_(x)).to(BF); continue
                w[x] = done(x)
                if w[x] is None:
                    if fc is None:
                        h = gm.power(H.clone(), GA).flip(0, 1).contiguous(); rot_h(h, SG[C]); h = [h.flip(0, 1).contiguous()]; fc = gm.Fac(h); free()
                    parts, q = enc.encode(had(T8.w(n_(x)).float() * SG[C], 1), fc, ST[r])
                    put_(n_(x), parts, ST[r], True, [C, len(q)]); w[x] = (had(q, 1) * SG[C]).to(BF); del parts, q; free()
        # ---- 注意
        w = {}; Y = lambda x: rms(x) * g["attn_norm"]; new = [x for x in AT if rate(x) != "keep" and not (DIR / n_(x)).exists()]
        H = moment(E, lambda x, u: [Y(x)[u]]) if set(new) - {"attn_output"} else None
        for x in ("attn_k", "attn_v"):
            if rate(x) == "keep":
                w[x] = A.w(n_(x)).to(BF); continue
            w[x] = done(x)
            if w[x] is None:
                t = {"q4_K": 12, "q5_K": 13}[rate(x)]; d = T8.t[n_(x)][0][:2]; q = T8.w(n_(x)).float(); im = H.diagonal()
                if ROTF:
                    q = had(q * SG[E], 1); h = H.clone(); rot_h(h, SG[E]); im = h.diagonal().clone(); del h
                q = dict(ggml=torch.from_numpy(kq(q, t, im)), t=t, d=d, rot=ROTF); save(q, DIR / n_(x)); w[x] = reopen(enc, q)
        rotated(("attn_q", "attn_gate"), E, H, w); del H
        rotated(("attn_output",), 4096, moment(4096, lambda x, u: [heads(Y(x), g, w)[u]]) if "attn_output" in new else None, w); free()
        for X in S:
            for k in range(len(X)):
                X[k] = att(X[k].to(DEV).float(), g, w).to(BF).to("cpu")
        del w; free()
        # ---- FFN
        w = {x: load(A, n_(x)).to(BF) for x in FF if rate(x) == "keep"}
        yf = lambda x, u: (rms(x) * g["ffn_norm"])[u]; order = None; WT = {x: GR["row"][l, x].to(DEV).clamp_min(1e-30) ** ROW for x in FF if GR and (l, x) in GR["row"]}
        if any(isinstance(rate(x), str) and rate(x)[0] == "t" for x in FF):  # 部品を、大事でない順に並べる
            if (DIR / n_("ffn_gate")).exists():
                order = torch.load(DIR / n_("ffn_gate"), map_location="cpu")["order"].to(DEV).long()
            else:
                w8 = {x: T8.w(n_(x)).to(BF) for x in FF}; nd = (w8["ffn_down"].float() ** 2).sum(0); q_ = {x: [0., 0.] for x in FF}
                for D, X in XC:
                    for k in range(len(X)):
                        for y in yf(X[k].to(DEV), D.use(k)).split(2048):
                            a_, u_ = lin(y, w8["ffn_gate"]), lin(y, w8["ffn_up"]); sg = torch.sigmoid(a_); si = a_ * sg; m_ = si * u_; om = 1 / (lin(m_, w8["ffn_down"]) ** 2).sum(-1, keepdim=True)
                            for x, p1, p2 in (("ffn_gate", ((sg + a_ * sg * (1 - sg)) * u_) ** 2, a_ ** 2), ("ffn_up", si ** 2, u_ ** 2), ("ffn_down", m_ ** 2, None)):
                                q_[x][0] = q_[x][0] + (om * p1).sum(0); q_[x][1] = q_[x][1] + (p2.sum(0) if p2 is not None else 0)
                imp = [(WT[x] if x in WT and x != "ffn_down" else nd * q_[x][0]) * (q_[x][1] if x != "ffn_down" else 1) for x in FF]; order = sum(v / v.sum() for v in imp).argsort()
                msg = ["大事な3割の部品が占める割合 " + " ".join(f"{float(v[order[-6144:]].sum() / v.sum()):.2f}" for v in imp)]; del w8, q_, a_, u_, sg, si, m_, om; free()

        def plain(xs, C, get):
            xs = [x for x in xs if rate(x) != "keep" and rate(x) not in KQ]; fc = hc = None
            for x in xs:
                w[x] = done(x)
                if w[x] is not None:
                    continue
                r = rate(x); top = int(r[1:]) if isinstance(r, str) else 0; rs = (1.5, 1.5) if top else ST[r]; down = x == "ffn_down"
                if fc is None:
                    h = moment(C, get, xs)
                    if down:
                        h = gm.ridge(h, *RD)
                        if order is not None:  # h は逆順なので、逆順の中での場所に直す
                            o_ = NF - 1 - order.flip(0); h = h[o_]; free(); h = h[:, o_].contiguous(); free()
                    else:
                        h = gm.power(h, GF)
                    if ROTF:  # 逆順をいったん戻してから回転する
                        h = h.flip(0, 1).contiguous(); free(); rot_h(h, SG[C]); h = h.flip(0, 1).contiguous(); free()
                    hc = h.cpu() if down and SWEEP > 1 else None; h = [h]; fc = gm.Fac(h); free()
                q, c = T8.w(n_(x)).float(), CA.get(l, {}); f_ = CARRY[num(r)]
                if f_ and "d_" + x in c:
                    q.view(len(q), -1, 256).mul_(torch.exp(f_ * (c["d_" + x].to(DEV) + c["s_" + x].to(DEV)[:, None]))[..., None])
                wt = WT.get(x)
                if order is not None:
                    q = (q[:, order] if down else q[order]).contiguous(); wt = wt if down or wt is None else wt[order]; free()
                q = had(q * SG[C], 1) if ROTF else q
                parts, q = enc.encode(q, fc, rs, wt=wt, top=top, H=hc) if down or not top else rows_(enc, q, fc, rs, wt, top)
                put_(n_(x), parts, rs, ROTF, [C, len(q)], order=None if order is None else order.cpu().int()); q = had(q, 1) * SG[C] if ROTF else q
                if order is not None:
                    b = order.argsort(); q = q[:, b] if down else q[b]
                w[x] = q.to(BF); del parts, q; free()
        for x in FF:  # CPU で計算する層
            if rate(x) in KQ:
                w[x] = done(x)
                if w[x] is None:
                    im, n = torch.zeros(NF if x == "ffn_down" else E, device=DEV), 0
                    for D, X in XC:
                        for k in range(len(X)):
                            for y in yf(X[k].to(DEV), D.use(k)).split(4096):
                                im += ((mid(y, w) if x == "ffn_down" else y) ** 2).sum(0); n += len(y)
                    q = dict(ggml=torch.from_numpy(kq(T8.w(n_(x)).float(), KQ[rate(x)], im / n)), t=KQ[rate(x)], d=T8.t[n_(x)][0][:2], rot=False); save(q, DIR / n_(x)); w[x] = reopen(enc, q)
        plain(("ffn_gate", "ffn_up"), E, lambda x, u: [yf(x, u)]); plain(("ffn_down",), NF, lambda x, u: (mid(y, w).flip(1) for y in yf(x, u).split(4096)))
        for X in S:
            for k in range(len(X)):
                X[k] = ffn(X[k].to(DEV).float(), g, w).to(BF).to("cpu")
        del w; free()
        say(f"{l + 1}/{LAYERS}層 ({time.time() - t0:.0f}秒、あと約{(time.time() - t_all) / (l + 1 - l0) * (LAYERS - l - 1) / 60:.0f}分、{vram()}) {' '.join(msg)}")
    T = torch.load(OUT / "teacher.pt"); O, on = head(T8, keep), T8.w("output_norm.weight"); new = NO.get("output_norm.weight", on if fresh else A.w("output_norm.weight"))
    rv, re_ = score(val, S[0], T["val"], on, O, new, pos), score(ev, S[1], T["ev"], on, O, new, pos)
    J = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    J[NAME] = {"選ぶ用": rv.tolist(), "文章ごと": re_.tolist(), "日本語か": ev.ja.tolist()}; put(RES, json.dumps(J, ensure_ascii=False))
    say(f"{NAME}  選ぶ用のずれ {rv[:, 0].mean():.4f}  採点用 {show(re_, ev.ja)}")


if __name__ == "__main__":
    main()
