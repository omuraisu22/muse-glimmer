#!/usr/bin/env python3
"""新しい圧縮 (Ora の作り方をまねる) を検討するための試し。TR_STAGE=bench: 読み出しの速さ"""
from glimmer_core import *


class Mod:
    def __init__(self, f):
        torch.zeros(1, device=DEV)
        self.cu = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        self.img, self.m = Path(f).read_bytes() + b"\0", ctypes.c_void_p()
        self.ok(self.cu.cuModuleLoadData(ctypes.byref(self.m), self.img))

    @staticmethod
    def ok(e):
        if e:
            raise RuntimeError(f"CUDA のエラー {e}")

    def fn(self, name):
        f = ctypes.c_void_p()
        self.ok(self.cu.cuModuleGetFunction(ctypes.byref(f), self.m, name.encode()))
        return f

    def go(self, f, grid, block, shmem, args):
        a = [ctypes.c_void_p(x.data_ptr()) if torch.is_tensor(x) else ctypes.c_int(x) if isinstance(x, (int, np.integer)) else x for x in args]  # ctypes のものは、そのまま渡す
        v = (ctypes.c_void_p * len(a))(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in a])
        self.ok(self.cu.cuLaunchKernel(f, *grid, *block, shmem, None, v, None))

    def prep(self, f, grid, block, shmem, args):
        """go と同じ計算を、くり返し呼べる形にしておく (小さい計算の時間に、Python の準備の時間が混ざらないように)"""
        a = [ctypes.c_void_p(x.data_ptr()) if torch.is_tensor(x) else ctypes.c_int(x) if isinstance(x, (int, np.integer)) else x for x in args]
        v = (ctypes.c_void_p * len(a))(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in a]); u = [ctypes.c_uint(int(x)) for x in (*grid, *block, shmem)]; k, ok = self.cu.cuLaunchKernel, self.ok
        return lambda keep=(a, args): ok(k(f, *u, None, v, None))


def timing(go):
    """1回の時間 (ms)。Windows の time.time は目盛りが粗いので、perf_counter で、0.15秒以上まとめて測る"""
    for _ in range(20):
        go()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(50):
        go()
    torch.cuda.synchronize(); n = max(50, int(.15 / max((time.perf_counter() - t) / 50, 1e-6))); r = []
    for _ in range(5):
        t = time.perf_counter()
        for _ in range(n):
            go()
        torch.cuda.synchronize(); r.append((time.perf_counter() - t) / n * 1e3)
    return sorted(r)[2]


def bench():
    M = Mod(ROOT / "loop" / env("TR_CUBIN", "v160-bench.cubin"))
    OLD_ = Mod(ROOT / "loop" / "tr3-run.cubin")
    torch.manual_seed(1); out = {}
    rnd = lambda n: torch.randint(-2**31, 2**31 - 1, (n,), dtype=torch.int32, device=DEV)

    def acts(K):
        q = torch.randint(-127, 128, (K // 32, 32), dtype=torch.int8, device=DEV); d = torch.full((K // 32, 2), 1e-3, dtype=torch.float16, device=DEV)
        return torch.cat((d.view(torch.uint8).view(-1, 4), q.view(torch.uint8)), 1).contiguous()
    for R, K, nm in ((19968, 6656, "ゲート＋up"), (6656, 19968, "down"), (4096, 6656, "注意 q")):
        fu = nm == "ゲート＋up"; N = R * K * (2 if fu else 1) / 1e9
        y, d, sv = acts(K), torch.empty(R + 512, device=DEV), torch.ones(R, device=DEV)
        nch = K // 32; nw = (nch + 31) // 32; r = {}
        y8 = torch.randint(-127, 128, (K,), dtype=torch.int8, device=DEV)
        w = [torch.randint(0, 256, (R, K // 256 * 66), dtype=torch.uint8, device=DEV) for _ in range(2 if fu else 1)]
        for v in w:
            v[:, :K // 128] = torch.full((R, K // 256), 1e-3, dtype=torch.float16, device=DEV).view(torch.uint8).view(R, -1)
        f = OLD_.fn("tr3_mv1g" if fu else "tr3_mv1")
        r["今の形式 2.06bit"] = (timing(lambda: OLD_.go(f, (R // 256, 1, 1), (32, nw, 1), nw * 64 * 4 * (2 if fu else 1), [w[0], w[-1], y, d, K // 256, nch, nch, R, 2])), 2.0625)
        del w; free()
        for b, tag, nt in ((1.5, "v15", "16段"), (1.5, "v8", "8段"), (2., "v20", "16段")):
            n = int(R * K * b / 32); w = [rnd(n) for _ in range(2 if fu else 1)]
            for wrap in (0, 1024):
                for u_ in ("", "u") if tag != "v15" else ("",):
                    f = M.fn(tag + ("g" if fu else "") + u_); sh = ((2 if fu else 1) * nw + 2) * 128 * 4
                    r[f"新しい形式 {b}bit {nt}{' 展開' if u_ else ''}{' (キャッシュから)' if wrap else ''}"] = (timing(lambda: M.go(f, (R // 256, 1, 1), (32, nw, 1), sh, [w[0], w[-1], y, d, sv, sv, nch, wrap])), b)
            del w; free()
        for b, tag in ((1.5, "ex15"), (2., "ex20"), (3., "ex30")):
            w = rnd(int(R * K * b / 32)); f = M.fn(tag)
            for wrap in (0, 1024):
                r[f"EXL3 {b}bit{' (キャッシュから)' if wrap else ''}"] = (timing(lambda: M.go(f, (R // 128, 1, 1), (32, 8, 1), 256 * 4, [w, y8, d, K // 256, wrap])) * (2 if fu else 1), b)
            del w; free()
        for k, (t, b) in r.items():
            say(f"{nm} {k}: {t:.3f}ms  {N / t * 1e3:.0f}G個/秒  {N * b / 8 / t * 1e3:.0f}GB/秒")
        out[nm] = r
    x = torch.randn(19968, device=DEV); su = torch.ones(19968, device=DEV); f = M.fn("actin"); y = acts(19968)
    for n in (6656, 19968):
        say(f"入力の回転と int8 化 {n}個: {timing(lambda: M.go(f, (n // 128, 1, 1), (128, 1, 1), 512, [x, su, y, n])) * 1e3:.1f}マイクロ秒")
    put(ROOT / "loop" / "lab-bench.json", json.dumps(out, ensure_ascii=False, indent=1))


# ---- 圧縮の質: 元のモデルの数層だけを、いろいろなやり方で圧縮したものに取りかえて、最後の答えのずれを測る
S0 = [0.0953, 0.1982, 0.4324, 0.567, 0.8575, 1.0672, 1.2562, 1.9743]
S1 = [0.0542, 0.1943, 0.3767, 0.6134, 0.813, 0.9982, 1.2826, 1.9673]


def had(W, d):
    """128個ずつのアダマール変換 (直交。2回かけると元に戻る)"""
    if d:
        return (W.view(len(W), -1, 128) @ HAD).view(W.shape)
    return (HAD @ W.view(-1, 128, W.shape[1])).view(W.shape)


def rot_h(H, s):  # H を書きかえて、回転した入力の関係にする
    H *= s[:, None]; H *= s
    for i in range(0, len(H), 2048):
        H[i:i + 2048] = had(H[i:i + 2048].contiguous(), 1)
    for i in range(0, len(H), 2048):
        H[:, i:i + 2048] = had(H[:, i:i + 2048].contiguous(), 0)
    return H


class Enc:
    """enc4 (2.06bit) と enc5 (1.56bit)。どちらも 256個ごとに倍率 1つ"""

    def __init__(self):
        import glimmer_make as gm
        self.gm, self.e4 = gm, gm.Encoder()
        self.m5 = Mod(ROOT / "loop" / "v160-enc5.cubin"); self.f5 = self.m5.fn("enc5")
        self.L5 = torch.tensor([-v for v in S0[::-1]] + S0 + [-v for v in S1[::-1]] + S1, device=DEV)

    def run(self, rate, W, Fb, M, D, sc, own, Er):
        if rate == 2:
            return self.e4.run(W, Fb, M, D, sc, own, Er)
        R = len(W)
        q = 1 / ((W ** 2).mean(1) + 1e-30)
        t = torch.empty((2, R, 256), device=DEV), torch.empty((R, 256), dtype=torch.uint8, device=DEV)
        self.m5.go(self.f5, (R // 256, 1, 1), (256, 1, 1), 0, [W, Fb, M, D, self.L5, sc, own, Er, t[0][0], t[0][1], t[1], q, 2])
        torch.cuda.synchronize()

    def quant(self, rate, w, fc, sweeps=1):
        """w: 行×列。fc は逆順でない H の分解なので、列を逆順にして使う。返り値: 圧縮して戻した重み"""
        w = w.flip(1).contiguous(); R, C = w.shape; rs = rate if isinstance(rate, tuple) else (rate,)
        Er = torch.empty((R, C), device=DEV); own = torch.empty((R, 256), dtype=torch.uint8, device=DEV)
        for a in range(0, C, 256):
            M1, Mb, Db = fc.col(a)
            Fb = (Er[:, :a] @ M1).contiguous() if a else torch.zeros((R, 256), device=DEV)
            e = torch.empty((R, 256), device=DEV); W = w[:, a:a + 256].contiguous()
            for r_ in rs:  # 2つ目からは、残った誤差を圧縮する
                self.run(r_, W, Fb, Mb, Db, torch.zeros(R, device=DEV), own, e)
                W = -e
            Er[:, a:a + 256] = e
            if CUDA and a % 2048 == 0:
                torch.cuda.synchronize()
        if fc.Hr is not None and sweeps and len(rs) == 1:
            H = fc.Hr.flip(0, 1)
            for a in range(0, C, 256):
                s_ = slice(a, a + 256); Hb = H[s_, s_].contiguous()
                L = torch.linalg.cholesky(Hb.flip(0, 1)); d = L.diagonal().clone()
                M, D = (L / d).flip(0, 1).contiguous(), (d ** 2).flip(0).contiguous()
                old = Er[:, s_].contiguous(); g = Er @ H[:, s_] - old @ Hb
                Fb = (torch.linalg.solve_triangular(M.T, g.T, upper=False).T / D).contiguous()
                e = torch.empty((R, 256), device=DEV)
                self.run(rate, w[:, s_].contiguous(), Fb, M, D, torch.zeros(R, device=DEV), own, e)
                J = lambda x: (((x @ Hb) * x).sum(1) + 2 * (x * g).sum(1)).view(-1, 256).sum(1)
                Er[:, s_] = torch.where((J(e) < J(old)).repeat_interleave(256)[:, None], e, old)
        return (w + Er).flip(1)


def quality():
    """TR_GROUPS="9-10:1.5,27-28:2": 調べる層と bit"""
    global HAD
    from glimmer_ora import Ora, hadamard
    from glimmer_eval import find, load
    import glimmer_make as gm
    HAD = hadamard(DEV)
    t0 = time.time()
    T8 = Gguf(Q8); V = Gguf(find("V141")); O19 = Ora(Path(r"D:\MuseWorkspace\ora19"), T8, DEV, decode); enc = Enc()
    z = np.load(DATA); keep = z["keep"]
    ja = z["ev_ja"]; pick = np.concatenate([np.flatnonzero(ja)[:int(env("TR_DOCS", "8"))], np.flatnonzero(~ja)[:int(env("TR_DOCS", "8"))]])
    ev, cal = Docs(z, "ev", pick=pick), Docs(z, "cal")
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep))
    uni = np.unique(np.concatenate([ev.ids.ravel(), cal.ids.ravel()])); eq = table([(T8, i) for i in uni], uni)
    X = {"元": ev.embed(eq)}; XC = cal.embed(eq); del eq; free()
    G_ = [(*map(int, a.split(":")[0].split("-")), float(a.split(":")[1])) for a in env("TR_GROUPS", "9-10:1.5,27-28:2").split(",")]
    KIND = [x for x in env("TR_KIND", "V141,Ora,なし,入力,入力(英語だけ)").split(",") if x and x != "-"]
    KATT = [x for x in env("TR_KATT", "注意V141,注意Ora,注意新A回転,注意新B回転,注意新Bなし").split(",") if x]
    PLAN = {"A": dict(attn_q=1.5, attn_k=(1.5, 1.5), attn_v=(2, 2), attn_gate=1.5, attn_output=2), "B": dict(attn_q=2, attn_k=(1.5, 1.5), attn_v=(2, 2), attn_gate=1.5, attn_output=(1.5, 1.5)),
            "C": dict(attn_q=2, attn_k=(1.5, 1.5), attn_v=(2, 2), attn_gate=2, attn_output=(1.5, 1.5))}
    last = max(b for _, b, _ in G_)
    gen = torch.Generator().manual_seed(7); sg = {n: (torch.randint(0, 2, (n,), generator=gen).float() * 2 - 1).to(DEV) for n in (E, NF, 4096)}
    so = {n: (torch.randint(0, 2, (n,), generator=gen).float() * 2 - 1).to(DEV) for n in (E, NF)}
    clone = lambda S: [x.clone() for x in S]
    info = {}
    for l in range(LAYERS):
        g, n_ = norms(T8, l), lambda x: f"blk.{l}.{x}.weight"
        grp = next((q for q in G_ if q[0] <= l <= q[1]), None); mine, matt = [], []
        if grp:
            a, b, rate = grp; mine = [f"{a}-{b}層 {rate}bit {k}" for k in KIND]; matt = [f"{a}-{b}層 {k}" for k in KATT]
            if l == a:
                for k in mine + matt:
                    X[k] = clone(X["元"])
        w = {x: T8.w(n_(x)).to(BF) for x in AT}
        if matt:
            HY, HO, nn = torch.zeros((E, E), device=DEV), torch.zeros((4096, 4096), device=DEV), 0
            for k in range(len(XC)):
                Y = rms(XC[k].to(DEV)) * g["attn_norm"]; u = cal.use(k); q = Y[u]; HY.addmm_(q.T, q); nn += len(q)
                q = heads(Y, g, w)[u]; HO.addmm_(q.T, q)
            del Y, q; HY /= nn; HO /= nn
            HY, HO = HY.cpu(), HO.cpu(); free()
        for kk, S in (*X.items(), *([("cal", XC)] if l <= last else [])):
            if kk in matt:
                continue
            for k in range(len(S)):
                S[k] = att(S[k].to(DEV).float(), g, w).to(BF).to("cpu")
        del w; free()
        for k in matt:
            t1, kd = time.time(), k.split()[-1]
            if kd in ("注意V141", "注意Ora"):
                w = {x: (load(V, n_(x)) if kd == "注意V141" else O19.w(n_(x))).to(BF) for x in AT}
            else:
                w, ro = {}, "回転" in kd; ga = float(kd.split("g")[1]) if "g" in kd else gm.GAMMA  # 名前の終わりの g1.0 は、大きな成分への偏り
                for nm_, xs, C in ((HY, ("attn_q", "attn_k", "attn_v", "attn_gate"), E), (HO, ("attn_output",), 4096)):
                    h = gm.power(nm_.to(DEV), ga).flip(0, 1).contiguous()
                    if ro:
                        rot_h(h, sg[C])
                    fc = gm.Fac([h]); del h
                    for x in xs:
                        q = T8.w(n_(x)).float()
                        q = enc.quant(PLAN[kd[3]][x], had(q * sg[C], 1) if ro else q, fc)
                        w[x] = (had(q, 1) * sg[C] if ro else q).to(BF); del q
                    del fc; free()
            S = X[k]
            for i in range(len(S)):
                S[i] = att(S[i].to(DEV).float(), g, w).to(BF).to("cpu")
            del w; free()
            print(f"  {l}層 {k} {time.time() - t1:.0f}秒 {vram()}", flush=True)
        if mine:
            w = {x: T8.w(n_(x)).to(BF) for x in FF}
            H1 = [torch.zeros((E, E), device=DEV) for _ in range(2)]; nn = [0, 0]
            for k, (idx, L) in enumerate(cal.b):
                y = rms(XC[k].to(DEV)) * g["ffn_norm"]; u = cal.use(k)
                for j, i in enumerate(idx):
                    q = y[j][u[j]]; f = int(bool(cal.ja[i])); H1[f].addmm_(q.T, q); nn[f] += len(q)
            H1 = [h.cpu() for h in H1]; free(); H2 = []
            for f in (0, 1):  # down の入力。1枚 1.6GB なので、1つずつ
                h = torch.zeros((NF, NF), device=DEV)
                for k, (idx, L) in enumerate(cal.b):
                    y = rms(XC[k].to(DEV)) * g["ffn_norm"]; u = cal.use(k)
                    for j, i in enumerate(idx):
                        if int(bool(cal.ja[i])) == f:
                            q = mid(y[j][u[j]], w); h.addmm_(q.T, q)
                H2.append(h.cpu()); del h; free()
            del w; free()
            for k in mine:
                t1, kd = time.time(), k.split()[-1]
                if kd in ("V141", "Ora"):
                    w = {x: (load(V, n_(x)) if kd == "V141" else O19.w(n_(x))).to(BF) for x in FF}
                else:
                    en = "英語だけ" in kd; ri, ro = kd != "なし", kd.startswith("両方"); w = {}

                    def mk(Hs):  # GPU の上で、英語だけか、全部の平均を作る
                        h = Hs[0].to(DEV)
                        if en:
                            return h.div_(nn[0])
                        for i in range(0, len(h), 1024):
                            h[i:i + 1024] += Hs[1][i:i + 1024].to(DEV)
                        return h.div_(sum(nn))
                    h = gm.power(mk(H1), gm.GAMMA).flip(0, 1).contiguous(); free()
                    if ri:
                        rot_h(h, sg[E])
                    fc = gm.Fac([h]); del h; free()
                    for x in FF:
                        R, C = (E, NF) if x == "ffn_down" else (NF, E)
                        if x == "ffn_down":
                            del fc; free(); h = gm.ridge(mk(H2), .1, .2)
                            if ri:
                                rot_h(h, sg[NF])
                            fc = gm.Fac([h]); del h; free()
                        q = T8.w(n_(x)).float()
                        if ri:
                            q = had(q * sg[C], 1)
                        if ro:
                            q = had(q * so[R][:, None], 0)
                        q = enc.quant(rate, q, fc)
                        if ro:
                            q = had(q, 0) * so[R][:, None]
                        if ri:
                            q = had(q, 1) * sg[C]
                        w[x] = q.to(BF); del q; free()
                    del fc; free()
                S = X[k]
                for i in range(len(S)):
                    S[i] = ffn(S[i].to(DEV).float(), g, w).to(BF).to("cpu")
                del w; free()
                print(f"  {l}層 {k} {time.time() - t1:.0f}秒 {vram()}", flush=True)
            del H1, H2
        w = {x: T8.w(n_(x)).to(BF) for x in FF}
        for kk, S in [*X.items(), *([("cal", XC)] if l < last else [])]:
            if kk in mine:
                continue
            for k in range(len(S)):
                S[k] = ffn(S[k].to(DEV).float(), g, w).to(BF).to("cpu")
        del w; free()
        if l == last:
            XC = None
        if l % 13 == 12 or grp:
            print(f"  {l + 1}/{LAYERS}層 {time.time() - t0:.0f}秒", flush=True)
    O, on = head(T8, keep), T8.w("output_norm.weight"); T = X.pop("元")
    P_ = ROOT / "loop" / "lab-quality.json"; J = json.loads(P_.read_text(encoding="utf-8")) if P_.exists() else {}
    for k, S in X.items():
        r = score(ev, S, T, on, O, on, pos); J[k] = {"文章ごと": r.tolist(), "日本語か": ev.ja.tolist()}
        a, b = r[ev.ja][:, 0].mean(), r[~ev.ja][:, 0].mean()
        say(f"{k}: 日本語 {a:.5f}  英語・コード {b:.5f}")
    put(P_, json.dumps(J, ensure_ascii=False))
    say(f"終わり {(time.time() - t0) / 60:.0f}分")


def main():
    begin()
    {"bench": bench, "quality": quality}[env("TR_STAGE", "bench")]()


if __name__ == "__main__":
    main()
