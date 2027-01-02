#!/usr/bin/env python3
"""1つの層の FFN を、GPU と CPU に分けて同時に計算する案の検討。部品 (19,968個) のうち、CPU の「効いている分だけ計算＋残りは見積もり」で足りるものを CPU に回したとき、答えがどれだけずれるかを測る。
元のモデル (Q8) の流れの上で、TR_LAYERS の層だけを調べる。結果は loop/hyb-result.json
部品の選び方: 計算しない分を、入力からの直線の式で当てたときの残り (CPU の誤差) − GPU で圧縮したときの誤差 の小さい順"""
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *

LS = [int(x) for x in env("TR_LAYERS", "5,13,20,27,34,41,48").split(",")]
KEEPS = [float(x) for x in env("TR_KEEP", "0.04,0.08,0.15").split(",")]  # しきい値: 部品の大事さの、上から何割を残すか
PHI, RANKS = (.15, .25, .35, .5, .7), (256, 512, 1024)
RSEL, CMP = int(env("TR_RSEL", "512")), env("TR_CMP", "")  # 部品を選ぶときに考える、見積もりの縮める数。くらべる今のモデル (V170)
DQ = float(env("TR_DQ", "0.05"))  # GPU で圧縮したときの誤差の目安 (gate と up を合わせて、部品の出力の大きさに対して)
RES, BB = ROOT / "loop" / "hyb-result.json", 2048


def tops(l, g, w, Y, ks=(250, 500, 1000, 2000, 4000)):
    """単語ごとに、大きい順に k個の部品だけを正確に計算し、残りを見積もり (R 512) で足したときの誤差。選ぶ手間がただだったときの、一番良い場合"""
    pn = g["post_ffw_norm"]; G8, U8, D8 = (w[x] for x in FF); dwn = (D8.float() * pn[:, None]).norm(dim=0); J = len(ks); S, my, wt = torch.zeros((E, E), device=DEV), 0, 0.; T, mt = torch.zeros((J, E, E), device=DEV), torch.zeros((J, E), device=DEV); sh, n = 0, 0

    def cut(h):  # 上から k 番目の大きさ
        e = (h * dwn).abs(); v = e.topk(max(ks), dim=1)[0]; return e, [v[:, k - 1:k] for k in ks], ((v ** 2).cumsum(1)[:, [k - 1 for k in ks]] / (e ** 2).sum(1, keepdim=True))
    for y in Y(0):
        h = F.silu(lin(y, G8)) * lin(y, U8); q = torch.rsqrt(((lin(h, D8)) ** 2).mean(-1, keepdim=True) + 1e-20); yq = y * q; S.addmm_(yq.T, yq); my = my + (yq * q).sum(0); wt += float((q * q).sum()); e, c, z = cut(h); sh = sh + z.sum(0); n += len(y)
        for j in range(J):
            r = lin(h * (e < c[j]), D8) * q; T[j].addmm_(yq.T, r); mt[j] += (r * q).sum(0)
    mu = my / wt; S -= torch.outer(my, mu); d = S.diagonal().mean(); S /= d; S.diagonal().add_(.03); L = torch.linalg.cholesky(S); V = [(y, F.silu(lin(y, G8)) * lin(y, U8)) for y in Y(1)]; V = [(y, h, rms(lin(h, D8), 1e-8) * pn) for y, h in V]; den = sum(float((a ** 2).sum()) for *_, a in V); o = {}
    for j, k in enumerate(ks):
        U = torch.linalg.solve_triangular(L, (T[j] - torch.outer(my, mt[j] / wt)) * pn / d, upper=False); Q = torch.linalg.qr(torch.randn(E, 1120, device=DEV))[0]
        for _ in range(3):
            Q = torch.linalg.qr(U.T @ (U @ Q))[0]
        W = U @ Q; ev, vv = torch.linalg.eigh(W.T @ W); vv = vv.flip(1); r = []
        for R_ in (0, 512, 1024):
            B, Vt = (torch.linalg.solve_triangular(L.T, W @ vv[:, :R_], upper=True), (Q @ vv[:, :R_]).T) if R_ else (None, None); e = 0.
            for y, h, a in V:
                E_, c, _ = cut(h); p = mt[j] / wt + ((((y - mu) @ B) @ Vt) / pn if R_ else 0); e += float(((a - rms(lin(h * (E_ >= c[j]), D8) + p, 1e-8) * pn) ** 2).sum())
            r.append(round(100 * e / den, 2))
        o[k] = [round(float(sh[j] / n), 3), *r]; del U, Q, W; free()
    say(f"  {l}層 単語ごとに大きい順に k個だけ計算: " + "  ".join(f"{k}個: 大きさの{v[0]:.0%} 誤差 0:{v[1]}% 512:{v[2]}% 1024:{v[3]}%" for k, v in o.items())); return o


def study(l, g, w, Y, wq=None):
    """Y(k): k=0 学習用、1 確かめ用の入力 y のまとまり。返り値: 表"""
    pn = g["post_ffw_norm"]; G8, U8, D8 = (w[x] for x in FF); dwn = (D8.float() * pn[:, None]).norm(dim=0); out = {}
    if wq is not None:  # 今の圧縮のままのときの誤差
        e, d_ = 0., 0.
        for y in Y(1):
            a, b = rms(lin(mid(y, w), D8), 1e-8) * pn, rms(lin(mid(y, wq), wq["ffn_down"]), 1e-8) * pn; e += float(((a - b) ** 2).sum()); d_ += float((a ** 2).sum())
        out["今"] = round(100 * e / d_, 3); say(f"  {l}層 {CMP} の FFN の誤差 {out['今']:.2f}%")
    s1, s2, n, smp = torch.zeros(NF, device=DEV), torch.zeros(NF, device=DEV), 0, []
    for y in Y(0):
        a = F.silu(lin(y, G8)); u = lin(y, U8); s1 += (u * u * a.abs()).sum(0); s2 += a.abs().sum(0); smp.append(a.abs()[n % 17::17].to(BF).cpu()); n += len(y)
    sc = (s1 / (s2 + 1e-6)).sqrt() * dwn; smp = (torch.cat(smp).float() * sc.cpu()).numpy().ravel()
    for K in KEEPS:
        thr = float(np.quantile(smp, 1 - K)); k = thr / sc.clamp_min(1e-12); gt = k.clamp_min(1.)
        for _ in range(60):
            gt = k * (1 + torch.exp(-gt))
        Syy, Sya, my, ma, ea, eh, kept, wt = torch.zeros((E, E), device=DEV), torch.zeros((E, NF), device=DEV), 0, 0, 0, 0, 0, 0.
        for y in Y(0):
            v = lin(y, G8); h = F.silu(v) * lin(y, U8); on = v >= gt; kept = kept + on.sum(0); q = torch.rsqrt(((lin(h, D8)) ** 2).mean(-1, keepdim=True) + 1e-20); eh = eh + ((h * q) ** 2).sum(0); a = h * ~on * q; y = y * q
            Syy.addmm_(y.T, y); Sya.addmm_(y.T, a); ea = ea + (a * a).sum(0); my = my + (y * q).sum(0); ma = ma + (a * q).sum(0); wt += float((q * q).sum())
        Sya -= torch.outer(my, ma / wt); Syy -= torch.outer(my, my / wt); ea = ea - ma ** 2 / wt; d = Syy.diagonal().mean(); L = torch.linalg.cholesky(Syy / d + .03 * torch.eye(E, device=DEV)); U = torch.linalg.solve_triangular(L, Sya / d, upper=False)
        gpu = DQ * eh * dwn ** 2 / n; tot = eh * dwn ** 2 / n; del Sya; order = (ea * dwn ** 2 / n - gpu).argsort(); Dw = (D8.float() * pn[:, None])
        for _ in range(3):  # 縮める数に限りのある見積もりで、当てられる分だけを引く。選んだ部品に合わせて、何度か決め直す
            i = order[:NF // 3]; T_ = (U[:, i] * 1.) @ Dw[:, i].T; Q_ = torch.linalg.qr(torch.randn(E, RSEL + 64, device=DEV))[0]
            for _ in range(3):
                Q_ = torch.linalg.qr(T_ @ (T_.T @ Q_))[0]
            cpu = (ea - ((Q_[:, :RSEL].T @ U) ** 2).sum(0) * d).clamp_min(0) * dwn ** 2 / n; order = (cpu - gpu).argsort()
        del U, Dw, T_, Q_; free(); r = {"残す割合": float(kept.float().mean() / n), "部品ごとの大きさの合計に対する CPU の残り": {}, "表": {}}
        for f in PHI:
            i = order[:int(NF * f)]; r["部品ごとの大きさの合計に対する CPU の残り"][f] = [float(cpu[i].sum() / tot.sum()), float(tot[i].sum() / tot.sum()), float(kept[i].float().mean() / n)]
        M = torch.zeros((len(PHI), NF), dtype=torch.bool, device=DEV)
        for j, f in enumerate(PHI):
            M[j, order[:int(NF * f)]] = True
        St, mt = torch.zeros((len(PHI), E, E), device=DEV), torch.zeros((len(PHI), E), device=DEV)
        for y in Y(0):
            v = lin(y, G8); h = F.silu(v) * lin(y, U8); q = torch.rsqrt(((lin(h, D8)) ** 2).mean(-1, keepdim=True) + 1e-20); a = h * (v < gt); yq = y * q
            for j in range(len(PHI)):
                t = lin(a * M[j], D8) * q; St[j].addmm_(yq.T, t); mt[j] += (t * q).sum(0)
        V = [(y, v := lin(y, G8), F.silu(v) * lin(y, U8)) for y in Y(1)]; T = [lin(h, D8) for *_, h in V]; A = [rms(t, 1e-8) * pn for t in T]; den = sum(float((a ** 2).sum()) for a in A); mu = my / wt
        for j, f in enumerate(PHI):
            C = (St[j] - torch.outer(my, mt[j] / wt)) * pn / d; U = torch.linalg.solve_triangular(L, C, upper=False); Q = torch.linalg.qr(torch.randn(E, max(RANKS) + 96, device=DEV))[0]
            for _ in range(3):
                Q = torch.linalg.qr(U.T @ (U @ Q))[0]
            W = U @ Q; ev, vv = torch.linalg.eigh(W.T @ W); vv = vv.flip(1); row = {}
            for R in (0, *RANKS, E):
                if R == E:
                    B, Vt = torch.linalg.solve_triangular(L.T, U, upper=True), None
                elif R:
                    B, Vt = torch.linalg.solve_triangular(L.T, W @ vv[:, :R], upper=True), (Q @ vv[:, :R]).T
                e = 0.
                for (y, v, h), t, a in zip(V, T, A):
                    p = mt[j] / wt + ((((y - mu) @ B) @ Vt if Vt is not None else (y - mu) @ B) / pn if R else 0); e += float(((a - rms(t - lin(h * (v < gt) * M[j], D8) + p, 1e-8) * pn) ** 2).sum())
                row["全部" if R == E else R] = round(100 * e / den, 3)
            r["表"][f] = row; del C, U, Q, W, B; free()
        out[K] = r; say(f"  {l}層 しきい値{K} 残す割合 {r['残す割合']:.4f}  " + "  ".join(f"CPU に{f:.0%}: " + "・".join(f"{a}:{b:.2f}%" for a, b in r["表"][f].items()) + f" (大きさの{r['部品ごとの大きさの合計に対する CPU の残り'][f][1]:.0%}、残す{r['部品ごとの大きさの合計に対する CPU の残り'][f][2]:.2%})" for f in PHI)); del Syy, L, St, V, T, A; free()
    return out


def main():
    begin()
    from glimmer_calib import mix
    z = np.load(DATA); tiny = int(env("V2_TEST", "0")) > 0; T8 = Gguf(Q8); tr = [Docs(z, "cal", pick=np.arange(4) if tiny else None)] + mix(int(env("TR_TOKENS", "60000")), 1, tiny); val = Docs(z, "val", pick=np.array([0, 9]) if tiny else None)
    Ds = tr + [val]; uni = np.unique(np.concatenate([d.ids.ravel() for d in Ds])); tab = table([(T8, i) for i in uni], uni); XS = [d.embed(tab) for d in Ds]; del tab; free()
    if CMP:
        from glimmer_attr import open_
        A = open_(CMP, T8)
    nm = lambda l, x: f"blk.{l}.{x}.weight"; G_ = [norms(T8, l) for l in range(max(LS) + 1)]; ex = ThreadPoolExecutor(1); read = lambda l: {x: T8.raw(nm(l, x)) for x in AT + FF}; nxt = ex.submit(read, 0); J, t0 = {}, time.time()
    say(f"GPU と CPU に分ける案の検討 ({LS}層、手がかり {sum(int(d.n.sum()) for d in tr)}語)")
    for l in range(max(LS) + 1):
        raw = nxt.result(); nxt = ex.submit(read, min(l + 1, max(LS))); g = G_[l]; w = {x: decode(raw.pop(x), *T8.t[nm(l, x)][:2]).to(BF) for x in AT}
        for S in XS:
            for k in range(len(S)):
                S[k] = att(S[k].to(DEV).float(), g, w).to(BF).to("cpu")
        w = {x: decode(raw.pop(x), *T8.t[nm(l, x)][:2]).to(BF) for x in FF}; free()
        if l in LS:
            def Y(q):
                for D, S in (list(zip(tr, XS)) if q == 0 else [(val, XS[-1])]):
                    for k in range(len(S)):
                        yield from (rms(S[k].to(DEV).float()) * g["ffn_norm"])[D.use(k) if q == 0 else D.ans(k) & D.use(k, 0)].split(BB)
            wq = {x: A.w(nm(l, x)).to(BF) for x in FF} if CMP else None; J[l] = {"上からk個": tops(l, g, w, Y), **(study(l, g, w, Y, wq) if env("TR_STAGE", "") != "tops" else {})}; wq = None; free(); put(RES, json.dumps(J, ensure_ascii=False, indent=1))
        for S in XS:
            for k in range(len(S)):
                S[k] = ffn(S[k].to(DEV).float(), g, w).to(BF).to("cpu")
        del w; free()
        if l % 10 == 9:
            print(f"  {l + 1}層 {time.time() - t0:.0f}秒 {vram()}", flush=True)
    say(f"おわり ({(time.time() - t0) / 60:.0f}分)")


if __name__ == "__main__":
    main()
