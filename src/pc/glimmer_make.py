#!/usr/bin/env python3
"""FFN の IQ2_XXS の重みを、同じ容量の自作の形式 (トレリス) に圧縮し直して、新しいモデルを作る。注意の重みは変えない。
1. 文章を流しながら、1層ずつ順番に圧縮する。前の層までの新しい重みを通った入力に合わせる
2. 最後の答えのずれを、元のモデルと比べる (glimmer_why.py が残した、元のモデルの最後の状態を使う)
3. 新しいモデルのファイルを組み立てる (V110 の写し + 新しい重み)
途中で止めても、次に起動すると続きから始まる。
TR_GRAD=名前 を付けると、glimmer_grad.py が集めた「答えへの効き方」を使う (行ごとの重さ TR_ROW 乗、単語ごとの重さ TR_TOK 乗)。
TR_CARRY=名前 を付けると、glimmer_learn.py がその名前で学習した倍率 (行ごと・256個ごと) を、目標の重みに掛けてから圧縮する (学習した分を引き継ぐ)。
TR_FIX=1 を付けると、前の層までにたまったずれのうち、down の入力から当てられる分を、down の目標の重みに足して打ち消す (元のモデルも一緒に流す)。
TR_RANGE=24-31 を付けると、その層だけ圧縮し直して、TR_BASE のモデルに入れたときのずれを測る (モデルは書き出さない)。
TR_PICK=b0,b1,b2 を付けると、試しの結果から選ぶ用のずれが一番小さい設定を使う。先頭 (手がかりなし) より良いものがなければ、何もしないで終わる。"""
import shutil
from glimmer_core import *
from glimmer_eval import find, load

NAME = env("TR_NAME", "V130")
DIR = OUT / NAME
CUBIN = Path(env("TR_CUBIN", str(ROOT / "loop" / "tr4-enc.cubin")))
RES, TRY = ROOT / "loop" / "make-result.json", ROOT / "loop" / "try-result.json"
GAMMA = float(env("TR_GAMMA", "0.5"))  # 大きな成分への偏りをどのくらい残すか
ITERS, SWEEPS = int(env("TR_ITERS", "2")), int(env("TR_SWEEPS", "1"))  # SWEEPS: 全部の列を決めたあと、決め直す回数
END = int(env("V2_END", str(LAYERS)))
BASE, GRAD, RANGE, CARRY = env("TR_BASE", "V110"), env("TR_GRAD", ""), env("TR_RANGE", ""), env("TR_CARRY", "")
FIX = env("TR_FIX", "") == "1"
ROW, TOK = float(env("TR_ROW", "1")), float(env("TR_TOK", "0.25"))
MAG = [7, 13, 27, 36, 52, 65, 85, 127]  # 8段の大きさ (tr3-mag.h と同じ)
UNIT = 127 / 2.131999969482422
LEV = torch.tensor([-v for v in reversed(MAG)] + MAG, dtype=torch.float32, device=DEV)
BIT = torch.arange(32, device=DEV)
COL = 4 * (2 * (BIT & 3) + (BIT >> 4)) + ((BIT >> 2) & 3)  # j ビット目に入れる列


class Encoder:
    """enc4.cu を動かす。GPU では nvcuda.dll から直接、作業場では同じ答えになる CPU 版 (emu4.so)"""

    def __init__(self):
        self.L = (LEV / UNIT).contiguous()
        if not CUDA:
            self.lib = ctypes.CDLL(os.environ["TR_EMU"])
            return
        torch.zeros(1, device=DEV)
        self.cu = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        self.mod, self.fn = ctypes.c_void_p(), ctypes.c_void_p()
        self.img = CUBIN.read_bytes() + b"\0"
        self.ok(self.cu.cuModuleLoadData(ctypes.byref(self.mod), self.img))
        self.ok(self.cu.cuModuleGetFunction(ctypes.byref(self.fn), self.mod, b"enc4"))

    @staticmethod
    def ok(e):
        if e:
            raise RuntimeError(f"CUDA のエラー {e}")

    def run(self, W, Fb, M, D, sc, own, Er, wt=None):  # wt: 行ごとの重さ。なければ、行の大きさにくらべた誤差を同じ重さで足す
        R = len(W)
        ms = (W ** 2).mean(1) + 1e-30
        q = 1 / ms if wt is None else wt
        q = (q.view(-1, 256) / (q * ms).view(-1, 256).mean(1, True)).view(-1).contiguous()
        if not CUDA:
            p = [ctypes.c_void_p(t.data_ptr()) for t in (W, Fb, M, D, self.L, sc, own, Er, q)]
            self.lib.enc4_rows(p[0], p[1], R, *p[2:], ITERS)
            return
        t = torch.empty((2, R, 256), device=DEV), torch.empty((R, 256), dtype=torch.uint8, device=DEV)
        a = [ctypes.c_void_p(x.data_ptr()) for x in (W, Fb, M, D, self.L, sc, own, Er, t[0][0], t[0][1], t[1], q)] + [ctypes.c_int(ITERS)]
        v = (ctypes.c_void_p * len(a))(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in a])
        self.ok(self.cu.cuLaunchKernel(self.fn, R // 256, 1, 1, 256, 1, 1, 0, None, v, None))


class Fac:
    """H = M D M^T (M は対角1の上三角)。前の列の誤差を、後ろの列で打ち消す順番。逆順の下三角 L のまま持つ"""

    def __init__(self, Hr):  # Hr は [逆順の H]。使い終わったらすぐに手放す (19968列だと1枚1.6GB)。見直しに使うときだけ残す
        L, info = torch.linalg.cholesky_ex(Hr[0])
        self.Hr = Hr[0] if SWEEPS and len(L) <= E else None
        Hr.clear()
        if int(info):
            raise RuntimeError("分解できませんでした")
        d = L.diagonal().clone()
        L /= d
        self.L, self.D, self.C = L, (d ** 2).flip(0).contiguous(), len(d)

    def col(self, a):
        C = self.C
        return (self.L[C - a:, C - a - 256:C - a].flip(0, 1).contiguous() if a else None), self.L[C - a - 256:C - a, C - a - 256:C - a].flip(0, 1).contiguous(), self.D[a:a + 256].contiguous()


def ridge(H, a, lam):  # 対角を少し足す。H は書きかえる
    d = H.diagonal().clone()
    H *= 1 - a
    H.diagonal().copy_(d + lam * d.mean())
    return H


def power(H, g):  # 大きな成分への偏りをならす。返り値は逆順
    ev, V = torch.linalg.eigh(H)
    k = (ev / ev.mean()).clamp_min(1e-6) ** g
    H = (V * k) @ V.T
    return ridge(H, .02, .02).flip(0, 1).contiguous()


def encode(enc, w, fc, wt=None):
    """w: 行×列 (float32)。返り値: 入れ物 (行×バイト)"""
    R, C = w.shape
    assert R % 256 == 0 and C % 256 == 0 and fc.C == C
    Er = torch.empty((R, C), device=DEV)
    own = torch.empty((C // 256, R, 256), dtype=torch.uint8, device=DEV)
    sc = torch.zeros((C // 256, R), device=DEV)
    for b in range(C // 256):
        a = b * 256
        M1, Mb, Db = fc.col(a)
        Fb = (Er[:, :a] @ M1).contiguous() if a else torch.zeros((R, 256), device=DEV)
        W, e = w[:, a:a + 256].contiguous(), torch.empty((R, 256), device=DEV)
        enc.run(W, Fb, Mb, Db, sc[b], own[b], e, wt)
        Er[:, a:a + 256] = e
        if CUDA and b % 8 == 7:
            torch.cuda.synchronize()
    if fc.Hr is not None:
        H = fc.Hr.flip(0, 1)
        for _ in range(SWEEPS):
            for b in range(C // 256):
                s_ = slice(b * 256, b * 256 + 256)
                Hb = H[s_, s_].contiguous()
                L = torch.linalg.cholesky(Hb.flip(0, 1)); d = L.diagonal().clone()
                M, D = (L / d).flip(0, 1).contiguous(), (d ** 2).flip(0).contiguous()
                old = Er[:, s_].contiguous()
                g = Er @ H[:, s_] - old @ Hb  # ほかの列の誤差が、この256列に与える影響
                Fb = (torch.linalg.solve_triangular(M.T, g.T, upper=False).T / D).contiguous()
                W, e, o, s = w[:, s_].contiguous(), torch.empty((R, 256), device=DEV), torch.empty((R, 256), dtype=torch.uint8, device=DEV), torch.zeros(R, device=DEV)
                enc.run(W, Fb, M, D, s, o, e, wt)
                J = lambda x: ((((x @ Hb) * x).sum(1) + 2 * (x * g).sum(1)) * (1 if wt is None else wt)).view(-1, 256).sum(1)
                better = (J(e) < J(old)).repeat_interleave(256)  # 256行のまとまりごとに、良くなったときだけ
                Er[:, s_] = torch.where(better[:, None], e, old)
                own[b] = torch.where(better[:, None], o, own[b]); sc[b] = torch.where(better, s, sc[b])
    del Er
    return pack(own, sc / UNIT)


def pack(own, sc):  # 1行 = [倍率 (16bitの小数) × B] + [32個ごとに A, B (32bitずつ)]
    B, R, _ = own.shape
    o = torch.empty((R, B * 66), dtype=torch.uint8, device=DEV)
    o[:, :2 * B] = sc.T.contiguous().to(torch.float16).view(torch.uint8).view(R, 2 * B)
    for i in range(0, R, 1024):
        v = own[:, i:i + 1024].transpose(0, 1).reshape(-1, 8 * B, 32)[:, :, COL].long()
        w = torch.stack((((v & 1) << BIT).sum(-1), ((v >> 1) << BIT).sum(-1)), -1)
        o[i:i + 1024, 2 * B:] = torch.where(w >= 1 << 31, w - (1 << 32), w).to(torch.int32).view(len(v), -1).contiguous().view(torch.uint8)
    return o


def dense(b, dtype=BF):  # 入れ物 → 重み。GPU の計算 (tr3.cuh) と同じ読み方
    R, B = b.shape[0], b.shape[1] // 66
    o = torch.empty((R, B * 256), dtype=dtype, device=DEV)
    inv = torch.argsort(COL)
    for i in range(0, R, 1024):  # 256行ごとに独立しているので、1024行ずつでよい
        v = b[i:i + 1024].to(DEV); n = len(v)
        w = v[:, 2 * B:].contiguous().view(torch.int32).view(n, 8 * B, 2, 1)
        x = ((w >> BIT.to(torch.int32)) & 1).to(torch.uint8)[..., inv]
        A, Q = x[:, :, 0].reshape(n // 256, 256, -1), x[:, :, 1].reshape(n // 256, 256, -1)
        up = lambda y, k: F.pad(y, (0, 0, k, 0))[:, :256]  # k 行前
        a1, a3, a4, b2, b4 = up(A, 1), up(A, 3), up(A, 4), up(Q, 2), up(Q, 4)
        lv = ((Q ^ a1 ^ a4) << 3) | ((A ^ a4 ^ b4) << 2) | ((a1 ^ a3) << 1) | (b2 ^ a4)
        d = v[:, :2 * B].contiguous().view(torch.float16).view(n, B, 1).float()
        o[i:i + 1024] = (LEV[lv.long()].view(n, B, 256) * d).view(n, -1).to(dtype)
    return o


def cancel(H, n, C, held, pn):
    """H (n語の合計、逆順)、C: 打ち消したいずれと入力の関係 (6656 x 19968)。held(): 取っておいた文章の (入力, ずれ)。
    ためし用の文章で一番当たる強さを選び、足す重みと、当たる割合を返す"""
    H, C = H.cpu(), C.cpu(); free()
    d, best = H.diagonal().mean(), (0., None, 0., 0.)
    for lam in (.3, 1., 3., 10.):
        h = H.to(DEV); h.diagonal().add_(lam * float(d))
        L = torch.linalg.cholesky(h)
        del h; free()
        D = torch.cholesky_solve(C.to(DEV).T, L).T.to(BF).contiguous()
        del L; free()
        a = b = t = 0.
        for y, r in held():
            p = F.linear(y.to(BF), D).float() * pn; r = r * pn
            a += float((p * r).sum()); b += float((p ** 2).sum()); t += float((r ** 2).sum())
        k = min(max(a / max(b, 1e-30), 0.), 1.)
        g = (2 * k * a - k * k * b) / t
        if g > best[0]:
            best = g, D.cpu(), k, lam
        del D; free()
    g, D, k, lam = best
    return (D.to(DEV).float() * k if D is not None else None), g, k, lam


def main():
    global ROW, TOK
    begin()
    if env("TR_PICK", ""):
        J = json.loads(TRY.read_text(encoding="utf-8"))
        v = {k: float(np.array(J[k]["選ぶ用"])[:, 0].mean()) for k in env("TR_PICK", "").split(",") if k in J}
        b = min(v, key=v.get)
        say("試しの結果: " + "、".join(f"{k} {x:.4f}" for k, x in v.items()))
        if not J[b]["手がかり"]:
            say("手がかりを使っても良くならなかったので、作り直しません。"); raise SystemExit(1)
        ROW, TOK = J[b]["行"], J[b]["単語"]
        say(f"一番良かった {b} (行の重さ {ROW}、単語の重さ {TOK}) で全部を圧縮し直します")
    DIR.mkdir(exist_ok=True)
    enc, A, T8 = Encoder(), Gguf(find(BASE)), Gguf(Q8)
    GR = torch.load(OUT / f"grad-{GRAD}.pt", map_location="cpu") if GRAD else None
    CA = torch.load(OUT / CARRY / "best.pt", map_location="cpu") if CARRY else {}
    z = np.load(DATA)
    keep = z["keep"]
    if int(env("V2_TEST", "0")):
        cal, val, ev = Docs(z, "cal", pick=np.arange(4)), Docs(z, "val", pick=np.array([0, 9])), Docs(z, "ev", pick=np.array([0, 1, 20, 21]))
    else:
        cal, val, ev = Docs(z, "cal"), Docs(z, "val"), Docs(z, "ev")
    todo = [n for n, (d, t, _) in A.t.items() if t == 16 and ".ffn_" in n]
    if RANGE:
        a_, b_ = map(int, RANGE.split("-"))
        todo = [n for n in todo if a_ <= int(n.split(".")[1]) <= b_]
    say(f"圧縮し直す重み {len(todo)}枚、合わせて {sum(A.size(n) for n in todo) / 2**30:.2f}GB (容量は変わりません)。文章 {len(cal.n)}本")
    f = DIR / "state.pt"
    if f.exists():
        st = torch.load(f)
        l0, XC, XV, XE, info = st["l"], st["c"], st["v"], st["e"], st["info"]
    else:
        pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep))
        small = A.t["token_embd.weight"][0][1] == len(keep)
        uni = np.unique(np.concatenate([d.ids.ravel() for d in (cal, val, ev)]))
        eq = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni)
        l0, XC, XV, XE, info = 0, cal.embed(eq), val.embed(eq), ev.embed(eq), {}
    XT, last = None, max((int(n.split(".")[1]) for n in todo), default=0)
    if FIX:  # 元のモデルの状態
        XT = torch.load(DIR / "teacher.pt") if (DIR / "teacher.pt").exists() else None
        if XT is None:
            u8 = np.unique(cal.ids)
            XT = cal.embed(table([(T8, i) for i in u8], u8))
    t_all = time.time()
    for l in range(l0, END):
        t0 = time.time()
        n_ = lambda x: f"blk.{l}.{x}.weight"
        g = norms(A, l)
        w = {x: A.w(n_(x)).to(BF) for x in AT}
        for S in (XC, XV, XE):
            for k in range(len(S)):
                S[k] = att(S[k].to(DEV).float(), g, w).to(BF).to("cpu")
        del w; free()
        if FIX and l <= last:  # 元のモデルも、この層の終わりまで進める
            g8 = norms(T8, l)
            for names, fn in ((AT, att), (FF, ffn)):
                w = {x: T8.w(n_(x)).to(BF) for x in names}
                for k in range(len(XT)):
                    XT[k] = fn(XT[k].to(DEV).float(), g8, w).to(BF).to("cpu")
                del w; free()
        w = {x: load(A, n_(x)).to(BF) for x in FF}
        yf = lambda D, S, k: (rms(S[k].to(DEV)) * g["ffn_norm"])[D.use(k)]  # 使う単語だけ (単語 × 6656)

        def carry(w, l, x):  # 学習した倍率を引き継ぐ
            q = CA.get(l, {})
            if "d_" + x in q:
                w.view(len(w), -1, 256).mul_(torch.exp(q["d_" + x].to(DEV) + q["s_" + x].to(DEV)[:, None]).to(w.dtype)[..., None])
            return w

        def redo(xs, C, get):
            xs = [x for x in xs if n_(x) in todo]
            if not xs:
                return
            fc, add = None, None
            if any(not (DIR / n_(x)).exists() for x in xs):
                H, n = torch.zeros((C, C), device=DEV), 0
                fix = FIX and xs == ["ffn_down"]

                def batch(k):  # 重みをつけた入力。fix のときは、打ち消したいずれも
                    y = get(cal, XC, k).float()
                    if fix:
                        m = cal.use(k)
                        d = F.linear(y.to(BF), wt8).float()
                        r = (XT[k].to(DEV).float() - XC[k].to(DEV).float())[m] / g["post_ffw_norm"] * (d ** 2).mean(-1, keepdim=True).sqrt() - d
                    if GR and TOK:  # 答えによく効く単語を重くする (gate と up は同じ H を使うので、間をとる)
                        i_, L_ = cal.b[k]
                        a = torch.stack([GR["tok"][l, x][torch.from_numpy(i_), :L_].to(DEV)[cal.use(k)].clamp_min(1e-20).log() for x in xs]).mean(0)
                        a = torch.exp(a * TOK / 2)[:, None] / GR["mid"][l, xs[0]] ** (TOK / 2)
                        y = y * a
                        if fix:
                            r = r * a
                    if C > E:
                        y = y.flip(1)  # 大きいものは、はじめから逆順で作る
                    return (y, r) if fix else (y, None)
                ks = list(range(len(XC)))
                if fix:
                    wt8, Cx = carry(T8.w(n_("ffn_down")), l, "ffn_down").to(BF), torch.zeros((E, NF), device=DEV)
                    out_ = ks[2::5]  # 強さを選ぶために取っておく文章
                    for k in ks:
                        if k not in out_:
                            y, r = batch(k)
                            H.addmm_(y.T, y); Cx.addmm_(r.T, y); n += len(y)
                    del y, r; free()
                    Hc, Cx = H.cpu(), Cx.cpu(); del H; free()
                    add, g_, k_, lam_ = cancel(Hc, n, Cx, lambda: (batch(k) for k in out_), g["post_ffw_norm"])
                    H = Hc.to(DEV); del Hc, Cx
                    add = None if add is None else add.flip(1).cpu(); free()
                    say(f"  {l}層  たまったずれのうち、打ち消せる分 {100 * g_:.1f}% (強さ {lam_}、倍率 {k_:.2f}、{vram()})")
                    ks = out_
                for k in ks:
                    y = batch(k)[0]
                    H.addmm_(y.T, y); n += len(y)
                if fix:
                    del wt8, y; free()
                H /= n
                H = [ridge(H, .1, .2) if C > E else power(H, GAMMA)]
                fc = Fac(H); free()
            ty = torch.cat([get(ev, XE, k)[::5].float() for k in range(len(XE))])
            for x in xs:
                w8 = T8.w(n_(x))
                r = ty @ w8.T; s = float((r ** 2).sum())
                e0 = float(((ty @ w[x].float().T - r) ** 2).sum()) / s
                p = DIR / n_(x)
                if not p.exists():
                    w8 = carry(w8, l, x)
                    if add is not None:
                        w8 += add.to(DEV)
                    b = encode(enc, w8, fc, GR["row"][l, x].to(DEV).clamp_min(1e-30) ** ROW if GR else None)
                    with open(str(p) + ".part", "wb") as o:
                        o.write(memoryview(b.cpu().numpy()).cast("B"))
                    os.replace(str(p) + ".part", p)
                    del b
                q = dense(torch.from_numpy(np.fromfile(p, np.uint8)).view(A.t[n_(x)][0][1], -1))
                info[n_(x)] = (round(e0, 5), round(float(((ty @ q.float().T - r) ** 2).sum()) / s, 5))
                w[x] = q
                del w8, r, q
                free()

        redo(("ffn_gate", "ffn_up"), E, yf)
        redo(("ffn_down",), NF, lambda D, S, k: mid(yf(D, S, k), w))
        for S in (XC, XV, XE):
            for k in range(len(S)):
                S[k] = ffn(S[k].to(DEV).float(), g, w).to(BF).to("cpu")
        del w; free()
        m = [f"{x[4:]} {info[n_(x)][0]:.4f}→{info[n_(x)][1]:.4f}" for x in FF if n_(x) in info]
        say(f"{l + 1}/{LAYERS}層 ({time.time() - t0:.0f}秒、あと約{(time.time() - t_all) / (l + 1 - l0) * (END - l - 1) / 60:.0f}分、{vram()})  " + "  ".join(m))
        if l % 4 == 3 or l == END - 1:
            save(dict(l=l + 1, c=XC, v=XV, e=XE, info=info), f)
            if FIX and l < last:
                save(XT, DIR / "teacher.pt")
    if END < LAYERS:
        return
    T = torch.load(OUT / "teacher.pt")
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep))
    O, on, new = head(T8, keep), T8.w("output_norm.weight"), A.w("output_norm.weight")
    rv, re_ = score(val, XV, T["val"], on, O, new, pos), score(ev, XE, T["ev"], on, O, new, pos)
    del O; free()
    if RANGE:
        J = json.loads(TRY.read_text(encoding="utf-8")) if TRY.exists() else {}
        J[NAME] = {"もと": BASE, "層": RANGE, "手がかり": GRAD, "行": ROW, "単語": TOK, "引き継ぎ": CARRY, "打ち消し": FIX, "選ぶ用": rv.tolist(), "文章ごと": re_.tolist(), "誤差": info}
        put(TRY, json.dumps(J, ensure_ascii=False, indent=1))
        say(f"試し {NAME} ({BASE} の {RANGE}層、行の重さ {ROW if GR else 'なし'}、単語の重さ {TOK if GR else 'なし'}、引き継ぎ {CARRY or 'なし'}、打ち消し {'あり' if FIX else 'なし'})  選ぶ用のずれ {rv[:, 0].mean():.4f}  採点用 {show(re_, ev.ja)}")
        f.unlink()
        if FIX and (DIR / "teacher.pt").exists():
            (DIR / "teacher.pt").unlink()
        return
    R = {"名前": NAME, "選ぶ用": rv.tolist(), "文章ごと": re_.tolist(), "日本語か": ev.ja.tolist(), "誤差": info}
    put(RES, json.dumps(R, ensure_ascii=False, indent=1))
    b = ROOT / "loop" / "why-result.json"
    if b.exists():
        say(f"最速版 (V110)      {show(np.array(json.loads(b.read_text(encoding='utf-8'))['最速版 (V110)']), ev.ja)}")
    say(f"自作の形式 {NAME}  {show(re_, ev.ja)}")
    o = G / f"Muse-Glimmer-1.5-30B-TR-{NAME}.gguf"
    if not o.exists():
        say("新しいモデルを書き出しています (約8GB)")
        p = Path(str(o) + ".part")
        shutil.copyfile(A.path, p)
        with open(p, "r+b") as h:
            for n in todo:
                b_ = (DIR / n).read_bytes()
                assert len(b_) == A.size(n), n
                h.seek(A.base + A.t[n][2]); h.write(b_)
        os.replace(p, o)
    say(f"できました: {o.name}")


if __name__ == "__main__":
    main()
