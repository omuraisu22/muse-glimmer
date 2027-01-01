#!/usr/bin/env python3
"""V160: 今のモデル (TR_BASE) から出発して、計画 (loop/TR_PLAN) にある重みだけを、元の重みから圧縮し直す。
 - 注意の q・gate・o は、入力側を 128個ずつのアダマール変換で混ぜてから、うちのトレリスで圧縮する。k と v はふつうの 4〜5bit
 - bit は 1.5625 (8段)、2.0625 (16段)、3.125 (1.5625 を2枚重ねる)。計画の "keep" は、今の重みのまま
 - 前の層までの新しい重みを通った入力に合わせて、1層ずつ順番に作る。手がかりの文章は 日本語・英語・コード
途中で止めても、次に起動すると続きから始まる。できた重みは glimmer/v2/名前/ に置く。最後に、元のモデルとのずれを測る。"""
from glimmer_core import *
from glimmer_eval import find, load
from glimmer_lab import Mod, had, rot_h
import glimmer_lab as lab
import glimmer_make as gm
from glimmer_ora import hadamard

NAME, BASE = env("TR_NAME", "V160"), env("TR_BASE", "V141")
DIR, RES = OUT / NAME, ROOT / "loop" / "remake-result.json"
GA, GF = float(env("TR_GA", "0.5")), float(env("TR_GAMMA", "0.5"))  # 大きな成分への偏り: 注意、FFN
CARRY = {1.5625: float(env("TR_C15", "1")), 3.125: float(env("TR_C30", "0.5")), 2.0625: float(env("TR_C20", "0"))}  # 学習した倍率をどれだけ引き継ぐか
E0, E1 = [.2258, .4888, .8693, 1.6805], [.1009, .5371, .8965, 1.6976]  # 1.5bit の段 (偶数行、奇数行)
ST = {1.5625: (1.5,), 2.0625: (2,), 3.125: (1.5, 1.5)}


class Enc:
    def __init__(self):
        self.e4 = gm.Encoder()
        self.L6 = torch.tensor([-v for v in E0[::-1]] + E0 + [-v for v in E1[::-1]] + E1, device=DEV)
        if CUDA:
            self.m = Mod(ROOT / "loop" / "v160-enc6.cubin"); self.f = self.m.fn("enc6")
        else:
            self.lib = ctypes.CDLL(os.environ["TR_EMU6"])

    def run(self, r, W, Fb, M, D, sc, own, Er):
        if r == 2:
            return self.e4.run(W, Fb, M, D, sc, own, Er)
        R, q = len(W), 1 / ((W ** 2).mean(1) + 1e-30)
        if not CUDA:
            p = [ctypes.c_void_p(t.data_ptr()) for t in (W, Fb, M, D, self.L6, sc, own, Er, q)]
            self.lib.enc6_rows(p[0], p[1], R, *p[2:], 2); return
        t = torch.empty((2, R, 256), device=DEV), torch.empty((R, 256), dtype=torch.uint8, device=DEV)
        self.m.go(self.f, (R // 256, 1, 1), (256, 1, 1), 0, [W, Fb, M, D, self.L6, sc, own, Er, t[0][0], t[0][1], t[1], q, 2])
        torch.cuda.synchronize()

    def encode(self, w, fc, rs):
        """w: 行×列。fc: 逆順の H の分解 (gm.Fac)。rs: 重ねる段 (1.5 か 2)。返り値: [(選んだビット, 倍率)…]、戻した重み"""
        R, C = w.shape
        assert R % 256 == 0 and C % 256 == 0 and fc.C == C
        Er = torch.empty((R, C), device=DEV)
        own = [torch.empty((C // 256, R, 256), dtype=torch.uint8, device=DEV) for _ in rs]; sc = [torch.zeros((C // 256, R), device=DEV) for _ in rs]
        for b in range(C // 256):
            a = b * 256; M1, Mb, Db = fc.col(a)
            Fb = (Er[:, :a] @ M1).contiguous() if a else torch.zeros((R, 256), device=DEV)
            W, e = w[:, a:a + 256].contiguous(), torch.empty((R, 256), device=DEV)
            for i, r in enumerate(rs):  # 2枚目からは、残った誤差を圧縮する
                self.run(r, W, Fb, Mb, Db, sc[i][b], own[i][b], e); W = -e
            Er[:, a:a + 256] = e
            if CUDA and b % 8 == 7:
                torch.cuda.synchronize()
        if fc.Hr is not None and len(rs) == 1:  # 見直し
            H = fc.Hr.flip(0, 1)
            for b in range(C // 256):
                s_ = slice(b * 256, b * 256 + 256); Hb = H[s_, s_].contiguous()
                L = torch.linalg.cholesky(Hb.flip(0, 1)); d = L.diagonal().clone()
                M, D = (L / d).flip(0, 1).contiguous(), (d ** 2).flip(0).contiguous()
                old = Er[:, s_].contiguous(); g = Er @ H[:, s_] - old @ Hb
                Fb = (torch.linalg.solve_triangular(M.T, g.T, upper=False).T / D).contiguous()
                e, o, s = torch.empty((R, 256), device=DEV), torch.empty((R, 256), dtype=torch.uint8, device=DEV), torch.zeros(R, device=DEV)
                self.run(rs[0], w[:, s_].contiguous(), Fb, M, D, s, o, e)
                J = lambda x: (((x @ Hb) * x).sum(1) + 2 * (x * g).sum(1)).view(-1, 256).sum(1)
                ok = (J(e) < J(old)).repeat_interleave(256)
                Er[:, s_] = torch.where(ok[:, None], e, old); own[0][b] = torch.where(ok[:, None], o, own[0][b]); sc[0][b] = torch.where(ok, s, sc[0][b])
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


def kq(w, t, imp):  # ふつうの 4〜5bit (ggml)
    w = w.cpu().contiguous(); R, C = w.shape; n = C // 256 * TYPES[t][2]; b = np.empty(R * n, np.uint8)
    f = LIB.ggml_quantize_chunk; f.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]; f.restype = ctypes.c_size_t
    i = imp.float().cpu().contiguous()
    assert f(t, w.data_ptr(), b.ctypes.data, 0, R, C, i.data_ptr()) == len(b)
    return b


SG = {}


def signs():
    g = torch.Generator().manual_seed(7)
    for n in (E, 4096):
        SG[n] = (torch.randint(0, 2, (n,), generator=g).float() * 2 - 1).to(DEV)


def reopen(enc, f):
    """置いてある重み → ふつうの重み"""
    q = torch.load(f, map_location="cpu")
    if "ggml" in q:
        return decode(q["ggml"].numpy(), q["d"], q["t"]).to(BF)
    w = sum(enc.undo(r, unpack2(o), s.to(DEV).float()) for r, (o, s) in zip(q["r"], q["s"]))
    if q["rot"]:
        w = had(w, 1) * SG[w.shape[1]]
    return w.to(BF)


def main():
    begin()
    lab.HAD = hadamard(DEV); signs(); DIR.mkdir(exist_ok=True)
    PL = json.loads((ROOT / "loop" / env("TR_PLAN", "v160-plan.json")).read_text())
    enc, A, T8 = Enc(), Gguf(find(BASE)), Gguf(Q8)
    cf = OUT / BASE / "best.pt"; CA = torch.load(cf, map_location="cpu") if cf.exists() else {}
    z = np.load(DATA); keep = z["keep"]; tiny = int(env("V2_TEST", "0")) > 0
    cal, val, ev = Docs(z, "cal", pick=np.arange(4) if tiny else None), Docs(z, "val", pick=np.array([0, 9]) if tiny else None), Docs(z, "ev", pick=np.array([0, 1, 20, 21]) if tiny else None)
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep))
    todo = [n for n, r in PL.items() if r != "keep"]
    say(f"{NAME}: {BASE} の {len(todo)}枚を、元の重みから作り直します。文章 {len(cal.n)}本")
    f = DIR / "state.pt"
    if f.exists():
        st = torch.load(f); l0, S = st["l"], st["S"]
    else:
        small = A.t["token_embd.weight"][0][1] == len(keep); uni = np.unique(np.concatenate([d.ids.ravel() for d in (cal, val, ev)]))
        eq = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni)
        l0, S = 0, [d.embed(eq) for d in (cal, val, ev)]
    t_all = time.time()

    def put_(nm, parts, rs, rot, d):  # 書き出す
        save(dict(r=rs, s=[(pack2(o), s.cpu().to(torch.float32)) for o, s in parts], rot=rot, d=d), DIR / nm)
    for l in range(l0, LAYERS):
        t0, n_, g = time.time(), (lambda x: f"blk.{l}.{x}.weight"), norms(A, l)
        rate = lambda x: PL.get(n_(x), "keep"); msg = []

        def done(x):
            return reopen(enc, DIR / n_(x)) if (DIR / n_(x)).exists() else None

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
        w, H, n = {}, torch.zeros((E, E), device=DEV), 0
        for k in range(len(S[0])):
            y = (rms(S[0][k].to(DEV)) * g["attn_norm"])[cal.use(k)]; H.addmm_(y.T, y); n += len(y)
        H /= n
        for x in ("attn_k", "attn_v"):
            if rate(x) == "keep":
                w[x] = A.w(n_(x)).to(BF); continue
            w[x] = done(x)
            if w[x] is None:
                t = {"q4_K": 12, "q5_K": 13}[rate(x)]; d = T8.t[n_(x)][0][:2]; b = kq(T8.w(n_(x)).float(), t, H.diagonal())
                save(dict(ggml=torch.from_numpy(b), t=t, d=d), DIR / n_(x)); w[x] = decode(b, d, t).to(BF)
        rotated(("attn_q", "attn_gate"), E, H, w)
        H = torch.zeros((4096, 4096), device=DEV)
        for k in range(len(S[0])):
            y = heads(rms(S[0][k].to(DEV)) * g["attn_norm"], g, w)[cal.use(k)]; H.addmm_(y.T, y)
        H /= n; rotated(("attn_output",), 4096, H, w); del H, y; free()
        for D in S:
            for k in range(len(D)):
                D[k] = att(D[k].to(DEV).float(), g, w).to(BF).to("cpu")
        del w; free()
        # ---- FFN (回転なし)
        w = {x: load(A, n_(x)).to(BF) for x in FF if rate(x) == "keep"}

        def plain(xs, C, get):
            xs = [x for x in xs if rate(x) != "keep"]; fc = None
            for x in xs:
                w[x] = done(x)
                if w[x] is not None:
                    continue
                if fc is None:
                    H, n = torch.zeros((C, C), device=DEV), 0
                    for k in range(len(S[0])):
                        y = get(k).float(); y = y.flip(1) if C > E else y; H.addmm_(y.T, y); n += len(y)
                    del y; H /= n; h = [gm.ridge(H, .1, .2) if C > E else gm.power(H, GF)]; del H; fc = gm.Fac(h); free()
                q, c = T8.w(n_(x)).float(), CA.get(l, {}); f_ = CARRY[rate(x)]
                if f_ and "d_" + x in c:
                    q.view(len(q), -1, 256).mul_(torch.exp(f_ * (c["d_" + x].to(DEV) + c["s_" + x].to(DEV)[:, None]))[..., None])
                parts, q = enc.encode(q, fc, ST[rate(x)]); put_(n_(x), parts, ST[rate(x)], False, [C, len(q)]); w[x] = q.to(BF); del parts, q; free()
        yf = lambda k: (rms(S[0][k].to(DEV)) * g["ffn_norm"])[cal.use(k)]
        plain(("ffn_gate", "ffn_up"), E, yf); plain(("ffn_down",), NF, lambda k: mid(yf(k), w))
        for D in S:
            for k in range(len(D)):
                D[k] = ffn(D[k].to(DEV).float(), g, w).to(BF).to("cpu")
        del w; free()
        say(f"{l + 1}/{LAYERS}層 ({time.time() - t0:.0f}秒、あと約{(time.time() - t_all) / (l + 1 - l0) * (LAYERS - l - 1) / 60:.0f}分、{vram()})")
        if l % 6 == 5 or l == LAYERS - 1:
            save(dict(l=l + 1, S=S), f)
    T = torch.load(OUT / "teacher.pt"); O, on, new = head(T8, keep), T8.w("output_norm.weight"), A.w("output_norm.weight")
    rv, re_ = score(val, S[1], T["val"], on, O, new, pos), score(ev, S[2], T["ev"], on, O, new, pos)
    J = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    J[NAME] = {"選ぶ用": rv.tolist(), "文章ごと": re_.tolist(), "日本語か": ev.ja.tolist()}; put(RES, json.dumps(J, ensure_ascii=False))
    say(f"{NAME}  選ぶ用のずれ {rv[:, 0].mean():.4f}  採点用 {show(re_, ev.ja)}")


if __name__ == "__main__":
    main()
