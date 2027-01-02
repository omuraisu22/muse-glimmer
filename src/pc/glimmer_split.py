#!/usr/bin/env python3
"""V190: 1つの層の FFN (部品 19,968個) を、GPU と CPU に分けて同時に計算するモデルを作る。
 - CPU: 大きく動くことは多いが、いつも動くわけではない部品。効いている分だけ 4bit で計算し、残りは見積もりで足す (src/dll/muse_ffn.c の muse_hyb)
 - GPU: 残りの部品。数が半分になるので、同じ GPU メモリで、1個あたりの bit を増やせる (ふつうは 3.06bit)
 - 見積もりは、GPU の圧縮でずれた分もいっしょに取り戻すように、GPU の重みを決めたあとで合わせる
前の層までの新しい重みを通った入力で、1層ずつ順番に作る。途中で止めても続きから。できるもの: glimmer/v2/名前/ (GPU の重み blk.*、CPU の分 cpu.*.pt)
TR_PLAN: 重みの名前 → bit、"split" → 層ごとの GPU の部品の数"""
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_est import q4, near4, int8, pack4
from glimmer_ffn import four as rows4, DS

NAME, BB = env("TR_NAME", "V190"), 2048
KEEP, K8, RANK = float(env("TR_KEEP", "0.04")), int(env("TR_K8", "128")), int(env("TR_RANK", "512"))  # しきい値 (大事さの上から何割)、見積もりの 8bit の行、全部の行
DQ = float(env("TR_DQ", "0.06"))  # GPU で圧縮したときの誤差の目安 (部品の選び方に使う)
NR = NF // 32


def solve_gt(k):  # silu(g) >= k になる g の下限
    v = k.clamp_min(1.)
    for _ in range(60):
        v = k * (1 + torch.exp(-v))
    return v


class Half:
    """CPU が受け持つ部品の計算 (PyTorch)。DLL と同じく、1bit の見渡しで見つけ、正確なゲートで決める"""

    def __init__(self, c):
        self.c = c = {k: v.to(DEV) if torch.is_tensor(v) else v for k, v in c.items()}; f = lambda q, s: (q.float() * s[:, None]).to(BF)
        self.u, self.dT, self.sg = f(c["qu"], c["tu"]), f(c["qd"], c["td"]).T.contiguous(), (c["sign"].float() * 2 - 1).to(BF); self.gate = decode(c["gate"].cpu().numpy(), [E, len(c["tu"])], 10)
        self.est = "P" in c
        if self.est:
            P = [c["P"].float() * c["ps"][:, None]] + ([c["P4"].float() * c["ps4"][:, None] * c["pin"]] if len(c["P4"]) else []); M = [c["M"].float() * c["ms"][:, None]] + ([c["M4"].float() * c["ms4"][:, None] * c["mc"]] if len(c["M4"]) else [])
            self.P, self.M = torch.cat(P), torch.cat(M)

    def hit(self, y):  # 1bit の見渡しで、候補になる部品
        c = self.c; return ((y @ c["mu"])[:, None] + lin(y[:, c["idx"].long()] * c["cr"], self.sg) * c["ts"]) >= c["tau"] * c["ts"]

    def core(self, y, stat=None):
        c = self.c; g = lin(y, self.gate); on = (g >= c["gt"]) & self.hit(y); a = F.silu(g) * lin(y * c["xin"], self.u)
        if stat is not None:
            stat.append((on, a))
        return lin((a - c["mean"]) * on, self.dT)

    def run(self, y):  # 出力の単位は、ふつうの ffn_down の出力と同じ
        o = self.core(y); c = self.c
        return (o + ((y @ self.P.T) @ self.M + c["con"] if self.est else 0)) * c["out"]


def choose(l, T8, g, Y, n_gpu):
    """部品の大事さ・しきい値と、GPU に置く部品 n_gpu 個を決める。Y(): 入力のまとまり"""
    nm = lambda x: f"blk.{l}.ffn_{x}.weight"; w = {x: T8.w(nm(x)).to(BF) for x in ("gate", "up", "down")}; pn = g["post_ffw_norm"]; dwn = (w["down"].float() * pn[:, None]).norm(dim=0)
    s1, s2, n, smp, wx, ae = torch.zeros(NF, device=DEV), torch.zeros(NF, device=DEV), 0, [], torch.zeros(E, device=DEV), torch.zeros(NF, device=DEV)
    for y in Y():
        a = F.silu(lin(y, w["gate"])); u = lin(y, w["up"]); s1 += (u * u * a.abs()).sum(0); s2 += a.abs().sum(0); smp.append(a.abs()[n % 17::17].to(BF).cpu()); n += len(y); wx += (y * y).sum(0); ae += ((a * u) ** 2).sum(0)
    sc = (s1 / (s2 + 1e-6)).sqrt() * dwn; thr = float(np.quantile((torch.cat(smp).float() * sc.cpu()).numpy().ravel(), 1 - KEEP)); del smp; gt = solve_gt(thr / sc.clamp_min(1e-12))
    S, A, my, ma, ea, eh, wt = torch.zeros((E, E), device=DEV), torch.zeros((E, NF), device=DEV), 0, 0, 0, 0, 0.
    for y in Y():
        v = lin(y, w["gate"]); h = F.silu(v) * lin(y, w["up"]); q = torch.rsqrt((lin(h, w["down"]) ** 2).mean(-1, keepdim=True) + 1e-20); eh = eh + ((h * q) ** 2).sum(0); a = h * (v < gt) * q; y = y * q
        S.addmm_(y.T, y); A.addmm_(y.T, a); ea = ea + (a * a).sum(0); my = my + (y * q).sum(0); ma = ma + (a * q).sum(0); wt += float((q * q).sum())
    A -= torch.outer(my, ma / wt); S -= torch.outer(my, my / wt); ea = ea - ma ** 2 / wt; d = S.diagonal().mean(); S /= d; S.diagonal().add_(.03); L = torch.linalg.cholesky(S); del S; U = torch.linalg.solve_triangular(L, A / d, upper=False); del A, L
    cpu, gpu = (ea - (U ** 2).sum(0) * d).clamp_min(0) * dwn ** 2, DQ * eh * dwn ** 2; del U, w; free(); o = (cpu - gpu).argsort(descending=True)
    a, b = o[:n_gpu].sort()[0], o[n_gpu:].sort()[0]; r = dict(CPUの大きさ=float((eh * dwn ** 2)[b].sum() / (eh * dwn ** 2).sum()), CPUの残り=float(cpu[b].sum() / (eh * dwn ** 2).sum()))
    return a, b, gt, wx / n, ae / n, r


def cpu_data(l, T8, sel, gt, wx, ae):
    """CPU に置く部品 sel の、4bit の行・1bit版・正確なゲート (q2_K)。返り値は Half に渡す辞書 (見積もりはまだない)"""
    from glimmer_remake import kq
    nm = lambda x: f"blk.{l}.ffn_{x}.weight"; n = len(sel); G8 = T8.w(nm("gate"))[sel]; gate = torch.from_numpy(kq(G8, 10, wx)); mu = G8.mean(0); cr = (G8 - mu).pow(2).mean(0).sqrt(); w = wx * cr ** 2; od = w.argsort(descending=True); cw = w[od].cumsum(0)
    tD, V = torch.empty((len(DS), n), device=DEV), []
    for i in range(0, n, 2048):
        q = ((G8[i:i + 2048] - mu) / cr)[:, od]; cs = (q.abs() * w[od]).cumsum(1); V.append(q >= 0)
        for z, D in enumerate(DS):
            tD[z, i:i + 2048] = cs[:, D - 1] / cw[D - 1]
    V = torch.cat(V); del G8, q, cs; free()
    U8 = T8.w(nm("up")); xin = (U8 ** 2).mean(0).sqrt(); qu, tu = zip(*[rows4(U8[sel[i:i + 2048]] / xin) for i in range(0, n, 2048)]); del U8
    D8 = T8.w(nm("down")); out = ((D8 ** 2) @ ae / ae.sum()).sqrt(); qd, td = zip(*[rows4((D8[:, sel[i:i + 2048]] / out[:, None]).T.contiguous()) for i in range(0, n, 2048)]); del D8; free()
    return dict(sel=sel, xin=xin, out=out, qu=torch.cat(qu), tu=torch.cat(tu), qd=torch.cat(qd), td=torch.cat(td), gate=gate, mu=mu, gt=gt[sel], mean=torch.zeros(n, device=DEV)), (cr, od, tD, V)


def look(c, aux, Y):
    """見渡しに使う列の数と、しきい値を決める: 本当に大きいとき (正確なゲートがしきい値以上) の、見積もりの平均のずれを直す。読む量が一番少なくなる列の数を選ぶ"""
    cr, od, tD, V = aux; n = V.shape[0]; gk = decode(c["gate"].cpu().numpy(), [E, n], 10); S = (V.float() * 2 - 1).to(BF); N0, D1, smp = torch.zeros(n, device=DEV), torch.zeros((len(DS), n), device=DEV), []; u = (c["qu"].float() * c["tu"][:, None]).to(BF); D2 = torch.zeros((len(DS), n), device=DEV)
    for y in Y():
        v = lin(y, gk); on = v >= c["gt"]; N0 += on.sum(0); xs, ba, sm, p, es = (y * cr)[:, od], (y @ c["mu"])[:, None], torch.zeros_like(v), 0, []
        for z, D in enumerate(DS):
            sm += lin(xs[:, p:D], S[:, p:D]); p = D; e = ba + sm * tD[z]; q = (e - v) * on; D1[z] += q.sum(0); D2[z] += (q * q).sum(0)
            if len(smp) < 4:
                es.append(e[::9].to(BF))
        if es:
            smp.append((on[::9], es))
    r, best = [], None
    for z, D in enumerate(DS):
        m0 = D1[z].sum() / N0.sum(); v0 = D2[z].sum() / N0.sum() - m0 ** 2; md = (D1[z] + 5 * m0) / (N0 + 5); sd = ((D2[z] + 5 * (v0 + m0 ** 2)) / (N0 + 5) - md ** 2).clamp_min(v0 * .05).sqrt(); cost = []
        for mg in (1., 0.):
            ta = c["gt"] + md - mg * sd; cf = float(np.mean([float((e[z].float() >= ta).float().mean()) for _, e in smp])); rc = sum(float(((e[z].float() >= ta) & o).sum()) for o, e in smp) / max(1., sum(float(o.sum()) for o, _ in smp)); cost += [n * D / 8e6 + cf * n * E * .328 / 1e6, cf, rc]
        r.append((D, *[round(v, 4) for v in cost]))
        if best is None or cost[0] < best[0]:
            best = cost[0], z, md
    z = best[1]; D = DS[z]; ix, k = od[:D].sort(); c.update(idx=ix.int(), cr=cr[ix], sign=V[:, :D][:, k], ts=tD[z], tau=(c["gt"] + best[2]) / tD[z]); del gk, S, u; free()
    return dict(列=D, 読む量と候補と見つけた割合=r[z])


def fit(c, l, T8, g, gpu, Y, YV, al=.03):
    """計算しない部品の平均と、残りの見積もりを決める。目標は、元のモデルの FFN の出力 − GPU の分 − CPU で正確に計算した分。gpu(y): GPU の分の出力"""
    nm = lambda x: f"blk.{l}.ffn_{x}.weight"; h = Half(c); c1, c2, k_, n = 0, 0, 0., 0
    for y in Y():
        st = []; h.core(y, st); on, a = st[0]; c1 = c1 + (a * ~on).sum(0); c2 = c2 + (~on).sum(0); k_ += float(on.float().mean()) * len(y); n += len(y)
    c["mean"] = c1 / (c2 + 3); h.c["mean"] = c["mean"]; w8 = {x: T8.w(nm(x)).to(BF) for x in ("gate", "up", "down")}; out = c["out"]; pn = g["post_ffw_norm"]
    S, T, sy, st_, wt = torch.zeros((E, E), device=DEV), torch.zeros((E, E), device=DEV), 0, 0, 0.
    full = lambda y: lin(F.silu(lin(y, w8["gate"])) * lin(y, w8["up"]), w8["down"])
    for y in Y():
        t = full(y); a = torch.rsqrt((t ** 2).mean(-1, keepdim=True) + 1e-20); r = (t - gpu(y) - h.core(y) * out) * a; yw = y * a; S.addmm_(yw.T, yw); T.addmm_(yw.T, r); sy = sy + (yw * a).sum(0); st_ = st_ + (r * a).sum(0); wt += float((a * a).sum())
    my, mt = sy / wt, st_ / wt; S -= torch.outer(sy, my); T -= torch.outer(sy, mt); V = [(y, full(y)) for y in YV()]; V = [(y, t, gpu(y) + h.core(y) * out, rms(t, 1e-8) * pn) for y, t in V]; del w8; free(); den = sum(float((a ** 2).sum()) for *_, a in V)
    err = lambda f: sum(float(((a - rms(k + f(y), 1e-8) * pn) ** 2).sum()) for y, t, k, a in V) / den
    d = S.diagonal().mean(); L = torch.linalg.cholesky(S / d + al * torch.eye(E, device=DEV)); U = torch.linalg.solve_triangular(L, (T * pn) / d, upper=False); Q = torch.linalg.qr(torch.randn(E, RANK + 96, device=DEV))[0]
    for _ in range(3):
        Q = torch.linalg.qr(U.T @ (U @ Q))[0]
    W = U @ Q; ev, vv = torch.linalg.eigh(W.T @ W); vv = vv.flip(1)[:, :RANK]; Br, Vr = torch.linalg.solve_triangular(L.T, W @ vv, upper=True), (Q @ vv).T / pn; del L, U, Q, W; free()
    e0, e1 = err(lambda y: mt), err(lambda y: ((y - my) @ Br) @ Vr + mt); c.update(four_(Br.T.contiguous(), S, T, al, my, mt, out)); h = Half(c); e2 = err(lambda y: ((y @ h.P.T) @ h.M + h.c["con"]) * out); del S, T, V; free()
    return dict(残す割合=round(k_ / n, 5), 見積もりなし=round(100 * e0, 3), 見積もり=round(100 * e1, 3), 丸めたあと=round(100 * e2, 3))


def four_(p, Syy, Syt, al, my, mt, out):  # glimmer_est.py の four と同じ。前の K8 行は 8bit、残りは 4bit
    d = Syy.diagonal(); pin = 1 / torch.sqrt(d + 1e-3 * d.mean()); P8, s8 = int8(p[:K8]); P4, s4 = q4(p[K8:] / pin, Syy * pin[:, None] * pin); P = torch.cat((P8.float() * s8[:, None], P4.float() * s4[:, None] * pin))
    A = (P @ Syy) @ P.T + al * d.mean() * (P @ P.T); A = (A + A.T) / 2; M = torch.cholesky_solve(P @ Syt, torch.linalg.cholesky(A + 1e-6 * A.diagonal().mean() * torch.eye(len(P), device=DEV))); M8, m8 = int8(M[:K8] / out); z = A.diagonal().sqrt()[K8:]
    mc = (M[K8:] * z[:, None]).pow(2).mean(0).sqrt().clamp_min(1e-20); M4, m4 = near4(M[K8:] / mc); M = torch.cat((M8.float() * m8[:, None] * out, M4.float() * m4[:, None] * mc))
    return dict(con=(mt - (my @ P.T) @ M) / out, pin=pin, mc=mc / out, P=P8, ps=s8, M=M8, ms=m8, P4=P4, ps4=s4, M4=M4, ms4=m4)


def write(D, f):
    """DLL が読む形 (MUSEHYB1) に書き出す。D: 層 → (GPU の部品の数, 辞書)"""
    L = sorted(D); head = bytearray(4096); struct.pack_into("<8s4I", head, 0, b"MUSEHYB1", len(L), E, 0, 0); at = 4096; pad = lambda n, a: (n + a - 1) // a * a
    with open(str(f) + ".part", "wb") as o:
        o.write(head)
        for i, l in enumerate(L):
            g, c = D[l]; n, d, K, R = len(c["tu"]), len(c["idx"]), len(c["ms"]), len(c["ms4"]); assert n % 64 == 0 and d % 512 == 0 and R % 16 == 0, (l, n, d, R)
            struct.pack_into("<6IQ", head, 24 + 32 * i, l, g, n, d, K, R, at); b = b"".join(c[k].float().cpu().numpy().astype("<f4").tobytes() for k in ("xin", "out", "con", "pin", "mc", "mu", "cr", "tu", "td", "gt", "tau", "ts", "mean", "ms", "ps", "ms4", "ps4")) + c["idx"].cpu().numpy().astype("<i4").tobytes()
            b += b"\0" * (pad(len(b), 64) - len(b)) + c["M"].cpu().contiguous().numpy().tobytes() + c["P"].cpu().contiguous().numpy().tobytes() + pack4(c["M4"].cpu()).numpy().tobytes() + pack4(c["P4"].cpu()).numpy().tobytes(); o.write(b); o.write(b"\0" * (pad(len(b), 4096) - len(b))); at += pad(len(b), 4096)
            s = c["sign"].cpu().view(n // 32, 32, d // 8, 8).to(torch.uint8); s = (s << torch.arange(8, dtype=torch.uint8)).sum(-1).to(torch.uint8).transpose(1, 2).contiguous().numpy().tobytes(); r = torch.cat((pack4(c["qu"].cpu()), pack4(c["qd"].cpu())), 1).numpy().tobytes(); t = c["gate"].cpu().numpy().tobytes()
            for v in (s, t, r):
                o.write(v); at += len(v)
            z = pad(at, 4096) - at; o.write(b"\0" * z); at += z
        o.seek(0); o.write(head)
    os.replace(str(f) + ".part", f); return at
