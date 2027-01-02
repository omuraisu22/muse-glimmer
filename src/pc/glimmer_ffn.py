#!/usr/bin/env python3
"""「効いている部品だけ計算する」層を CPU 側に増やす (TR_ADD=11,12)。今の補助ファイル (muse-ffn.bin と .cols) に、新しい層の分を足したものを作る。
TR_BASE のモデルを通った入力で、部品の大事さ・しきい値・1bit版で見渡すときのずれを測る。正確なゲートは TR_BASE の重み (q2_K) を使う。
残りの見積もり (P と M) は空けておくので、このあと glimmer_est.py で全部の層の分を作る。
できるもの: glimmer/llama-r/muse-ffn-<層の数>.bin と .cols、loop/ffn-result.json
TR_CHECK=1: もうある層を作り直して、今のファイルの中身と比べるだけ (確かめ用)"""
from glimmer_core import *

BASE, ADD = env("TR_BASE", "V180"), [int(v) for v in env("TR_ADD", "11,12").split(",")]
CHECK = env("TR_CHECK", "") == "1"
DIR = Path(env("TR_FFN_OUT", str(G / "llama-r")))
RES = ROOT / "loop" / "ffn-result.json"
MORE = int(env("TR_TOKENS", "60000"))  # 手がかりに足す語数
DS = [1024, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120, 5632, 6656]  # 見渡しに使う列の数の候補
MG = (0., 1.)  # 候補の余裕 (DLL の 4g0.0)。列の数は、前の11層と同じく 1.0 のときの読む量で決める


def four(x):
    """行ごとに 4bit (-8〜7) に。make.c の quant と同じで、倍率を10通り試して誤差が最小のもの"""
    mx, xx, best = x.abs().amax(1).clamp_min(1e-12), (x * x).sum(1), None
    for k in range(10):
        q = (x / (mx * (.45 + .6 * k / 9) / 7)[:, None]).round().clamp(-8, 7); a, b = (q * x).sum(1), (q * q).sum(1) + 1e-12; e = xx - a * a / b
        if best is None:
            best = [e, a / b, q.to(torch.int8)]
        else:
            ok = e < best[0]; best = [torch.where(ok, e, best[0]), torch.where(ok, a / b, best[1]), torch.where(ok[:, None], q.to(torch.int8), best[2])]
    return best[2], best[1]


def pack4(q):  # 64個ごとに、前の32個が下の4bit、後ろの32個が上の4bit、値+8
    b = (q.to(torch.int16) + 8).to(torch.uint8).view(len(q), -1, 2, 32)
    return (b[:, :, 0] | (b[:, :, 1] << 4)).reshape(len(q), -1)


def split(f, n, step=2048):
    return torch.cat([f(i, min(n, i + step)) for i in range(0, n, step)])


def build(l, A, T8, g, gk, Y, R=512):
    """Y(): 入力 y のまとまりを順に返す。返り値: 補助ファイルの1層分 (float の並び、1bit版、行) と .cols の1層分"""
    nm = lambda x: f"blk.{l}.ffn_{x}.weight"; pn = g["post_ffw_norm"]; r = {}
    # 入力と、部品の出力の大きさ
    U8, G8 = T8.w(nm("up")), T8.w(nm("gate")); ub, gb = U8.to(BF), G8.to(BF); wx, ae, n = torch.zeros(E, device=DEV), torch.zeros(NF, device=DEV), 0
    for y in Y():
        h = F.silu(lin(y, gb)) * lin(y, ub); wx += (y ** 2).sum(0); ae += (h ** 2).sum(0); n += len(y)
    wx /= n; ae /= n; del ub, gb, h
    # up の行と down の列を 4bit に
    xin = (U8 ** 2).mean(0).sqrt(); qu, tu = zip(*[four(U8[i:i + 2048] / xin) for i in range(0, NF, 2048)]); qu, tu = torch.cat(qu), torch.cat(tu); del U8
    D8 = T8.w(nm("down")); out = ((D8 ** 2) @ ae / ae.sum()).sqrt(); D8 = (D8 / out[:, None]).T.contiguous()
    qd, td = zip(*[four(D8[i:i + 2048]) for i in range(0, NF, 2048)]); qd, td = torch.cat(qd), torch.cat(td); del D8; free()
    u = split(lambda a, b: (qu[a:b].float() * tu[a:b, None]).to(BF), NF); d = split(lambda a, b: (qd[a:b].float() * td[a:b, None]).to(BF), NF)
    rows = torch.cat((pack4(qu), pack4(qd)), 1).cpu().numpy(); del qu, qd; free()
    # 部品の大事さ と しきい値 (4% を残す)
    dwn = split(lambda a, b: (d[a:b].float() * (out * pn)).norm(dim=1), NF); s1, s2, smp, c = torch.zeros(NF, device=DEV), torch.zeros(NF, device=DEV), [], 0
    for y in Y():
        gg = F.silu(lin(y, gk)).abs(); v = lin(y * xin, u); s1 += (v * v * gg).sum(0); s2 += gg.sum(0); smp.append(gg[(-c) % 23::23].to(BF).cpu()); c += len(y)
    sc = (s1 / (s2 + 1e-6)).sqrt() * dwn; smp = (torch.cat(smp).float() * sc.cpu()).numpy().ravel(); thr = float(np.quantile(smp, 1 - .04)); del smp, v
    k = thr / sc.clamp_min(1e-12); gt = k.clamp_min(1.)
    for _ in range(60):
        gt = k * (1 + torch.exp(-gt))
    # 1bit版 (符号だけ)
    mu = G8.mean(0); cr = (G8 - mu).pow(2).mean(0).sqrt(); w = wx * cr ** 2; od = w.argsort(descending=True); cw = w[od].cumsum(0)
    bits, sg, tD, ts = np.empty(NF * E // 8, np.uint8), torch.empty((NF, E), dtype=BF, device=DEV), torch.empty((len(DS), NF), device=DEV), torch.empty(NF, device=DEV)
    for i in range(0, NF, 2048):
        j = min(NF, i + 2048); q = (G8[i:j] - mu) / cr; ts[i:j] = (q.abs() * w).sum(1) / w.sum()
        b = (q >= 0).view((j - i) // 32, 32, E // 8, 8); b = (b.to(torch.uint8) << torch.arange(8, device=DEV, dtype=torch.uint8)).sum(-1).to(torch.uint8).transpose(1, 2)
        bits[i * E // 8:j * E // 8] = b.contiguous().view(-1).cpu().numpy(); q = q[:, od]; sg[i:j] = ((q >= 0).float() * 2 - 1).to(BF); cs = (q.abs() * w[od]).cumsum(1)
        for z, D in enumerate(DS):
            tD[z, i:j] = cs[:, D - 1] / cw[D - 1]
    del G8, q, cs, b; free()
    # 見渡しのずれ (本当に大きいとき) と、計算しない部品の平均
    N0, D1, D2, c1, c2, n_ = torch.zeros(NF, device=DEV), torch.zeros((len(DS), NF), device=DEV), torch.zeros((len(DS), NF), device=DEV), torch.zeros(NF, device=DEV), torch.zeros(NF, device=DEV), 0
    keepE, dT, sumr, kept = [], d.T.contiguous(), torch.zeros(E, device=DEV), 0.
    for y in Y():
        v = lin(y, gk); on = v >= gt; a = F.silu(v) * lin(y * xin, u); N0 += on.sum(0); c1 += (a * ~on).sum(0); c2 += (~on).sum(0); kept += float(on.float().mean()) * len(y); n_ += len(y)
        xs, ba, sm, p = (y * cr)[:, od], (y @ mu)[:, None], torch.zeros_like(v), 0; es = []
        for z, D in enumerate(DS):
            sm += lin(xs[:, p:D], sg[:, p:D]); p = D; e = ba + sm * tD[z]; q = (e - v) * on; D1[z] += q.sum(0); D2[z] += (q * q).sum(0)
            if len(keepE) < 3:
                es.append(e[::9].to(BF))
        if es:
            keepE.append((on[::9], es))
    mean = c1 / (c2 + 3); bi, sd, rs = torch.empty_like(D1), torch.empty_like(D1), []
    for z, D in enumerate(DS):
        m0 = D1[z].sum() / N0.sum(); v0 = D2[z].sum() / N0.sum() - m0 ** 2; md = (D1[z] + 5 * m0) / (N0 + 5); sd[z] = ((D2[z] + 5 * (v0 + m0 ** 2)) / (N0 + 5) - md ** 2).clamp_min(v0 * .05).sqrt(); bi[z] = -md
        for mg in MG:
            ta = gt - bi[z] - mg * sd[z]; cf = np.mean([float((e[z].float() >= ta).float().mean()) for _, e in keepE]); rc = sum(float(((e[z].float() >= ta) & o).sum()) for o, e in keepE) / sum(float(o.sum()) for o, _ in keepE)
            rs.append((D, mg, round(cf, 4), round(rc, 4), round(D / E * 16.6 + cf * NF * E * .328 / 1e6, 2)))
    del sg, keepE, es, e, xs, sm, q; free()
    # 見積もりなしのときの定数 (glimmer_est.py で差しかえる)
    w8 = {x: T8.w(nm(x)).to(BF) for x in ("gate", "up", "down")}; n_ = 0
    for y in Y():
        t = lin(F.silu(lin(y, w8["gate"])) * lin(y, w8["up"]), w8["down"]); v = lin(y, gk); a = F.silu(v) * lin(y * xin, u); sumr += (t / out - lin((a - mean) * (v >= gt), dT)).sum(0); n_ += len(y)
    con = sumr / n_; del w8, dT, u, d, a, v, t; free()
    o1, o0 = torch.ones(R, device=DEV), torch.zeros(16, device=DEV); o0[0] = thr
    fl = torch.cat([xin, out, sc, tu, td, o0, mu, cr, ts, bi[-1], sd[-1], o1, mean, con, o1]).cpu().numpy().astype("<f4")
    j = min((i for i, v in enumerate(rs) if v[1] == MG[-1]), key=lambda i: rs[i][4]); D = rs[j][0]; z = DS.index(D); ix = od[:D].sort()[0].cpu().numpy().astype("<i4")
    col = struct.pack("<2I", l, D) + ix.tobytes() + b"".join(v[z].cpu().numpy().astype("<f4").tobytes() for v in (tD, bi, sd))
    r.update(語=n_, 列=D, 候補=[v for v in rs if v[0] == D], 全部の列=rs[-2:], 残す割合=kept / n_, thr=thr)
    return fl, bits, rows, col, r


def main():
    begin()
    from glimmer_attr import open_
    from glimmer_calib import mix
    z = np.load(DATA); keep = z["keep"]; tiny = int(env("V2_TEST", "0")) > 0
    T8 = Gguf(Q8); A = open_(BASE, T8); old = np.memmap(SPARSE, np.uint8, "r"); hd = bytearray(old[:4096].tobytes()); nl, K = struct.unpack_from("<I", hd, 8)[0], struct.unpack_from("<I", hd, 20)[0]
    have = [struct.unpack_from("<I", hd, 88 + 16 * i)[0] for i in range(nl)]; R = struct.unpack_from("<I", hd, 92)[0]
    assert K == 1 and (CHECK or not set(ADD) & set(have)), (K, have)
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep)); small = A.t["token_embd.weight"][0][1] == len(keep)
    D_ = [Docs(z, "cal", pick=np.arange(6) if tiny else None)] + mix(MORE, 1, tiny)
    uni = np.unique(np.concatenate([d.ids.ravel() for d in D_])); tab = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni)
    XS = [d.embed(tab) for d in D_]; del tab; free(); nm = lambda l, x: f"blk.{l}.{x}.weight"; new, res, t0 = [], {}, time.time()
    say(f"部品しぼりの層を足します ({BASE}、{ADD}層、文章 {sum(len(d.n) for d in D_)}本 {sum(int(d.n.sum()) for d in D_)}語)")
    for l in range(max(ADD) + 1):
        g, w = norms(A, l), {x: A.w(nm(l, x)).to(BF) for x in AT}
        for S in XS:
            for k in range(len(S)):
                S[k] = att(S[k].to(DEV).float(), g, w).to(BF).to("cpu")
        w = {x: A.w(nm(l, x)).to(BF) for x in FF}; free()
        if l in ADD:
            def Y():
                for D, S in zip(D_, XS):
                    for k in range(len(S)):
                        yield from (rms(S[k].to(DEV).float()) * g["ffn_norm"])[D.use(k)].split(2048)
            gk = w.pop("ffn_gate"); w = None; free()
            fl, bits, rows, col, r = build(l, A, T8, g, gk, Y, R); res[l] = r; new.append((l, fl, bits, rows, col)); say(f"  {l}層 {r} ({time.time() - t0:.0f}秒、{vram()})")
            if CHECK:
                i = have.index(l); p = struct.unpack_from("<Q", hd, 96 + 16 * i)[0]; nf = len(fl); o = np.frombuffer(old[p:p + nf * 4].tobytes(), "<f4"); q = p + (nf * 4 + 2 * R * E + 4095) // 4096 * 4096
                at, C = 0, {}
                for n, c in (("xin", E), ("out", E), ("sc", NF), ("tu", NF), ("td", NF), ("thr", 16), ("mu", E), ("cr", E), ("ts", NF), ("bi", NF), ("sd", NF), ("ps", R), ("mean", NF), ("con", E), ("ms", R)):
                    a, b = fl[at:at + c], o[at:at + c]; at += c; C[n] = (round(float(np.corrcoef(a, b)[0, 1]), 5) if c > 16 and a.std() > 0 and b.std() > 0 else None, round(float(np.median(a / np.where(b == 0, 1e-30, b))), 5))
                say("  今のファイルとの比べ (相関、比の真ん中)", C, "1bit版が同じ %.6f" % float((np.asarray(old[q:q + len(bits)]) == bits).mean()), "行が同じ %.6f" % float((np.asarray(old[q + len(bits):q + len(bits) + rows.size]) == rows.ravel()).mean()))
        w = {x: A.w(nm(l, x)).to(BF) for x in FF} if w is None else w
        for S in XS:
            for k in range(len(S)):
                S[k] = ffn(S[k].to(DEV).float(), g, w).to(BF).to("cpu")
        del w; free()
    if CHECK:
        return
    nf = 4 * E + 6 * NF + 16 + R + NF + E + R; meta = (nf * 4 + 2 * R * E + 4095) // 4096 * 4096; body = meta + NF * E // 8 + NF * E; end = 4096 + nl * body; assert len(old) == end, (len(old), end)
    o = DIR / f"muse-ffn-{nl + len(new)}.bin"; p = Path(str(o) + ".part"); struct.pack_into("<I", hd, 8, nl + len(new))
    for i, (l, *_) in enumerate(new):
        struct.pack_into("<IIQ", hd, 88 + 16 * (nl + i), l, R, end + i * body)
    with open(p, "wb") as f:
        f.write(bytes(hd))
        for i in range(4096, end, 64 << 20):
            f.write(memoryview(np.array(old[i:min(end, i + (64 << 20))])))
        for l, fl, bits, rows, _ in new:
            assert len(fl) == nf; f.write(fl.tobytes()); f.write(b"\0" * (meta - nf * 4)); f.write(memoryview(bits)); f.write(memoryview(rows).cast("B"))
    cols = bytearray(Path(str(SPARSE) + ".cols").read_bytes()); struct.pack_into("<I", cols, 8, struct.unpack_from("<I", cols, 8)[0] + len(new)); put_b(Path(str(o) + ".cols"), bytes(cols) + b"".join(v[4] for v in new))
    os.replace(p, o); s = Sparse(o)
    for l, fl, *_ in new:  # 読み戻して確かめる
        v = s.load(l); assert torch.equal(v["xin"].cpu(), torch.from_numpy(fl[:E].copy())) and float(v["thr"][0]) == res[l]["thr"]
    put(RES, json.dumps({"もと": BASE, "層": res}, ensure_ascii=False, indent=1)); say(f"できました: {o.name} ({o.stat().st_size / 1e6:.0f}MB、{(time.time() - t0) / 60:.0f}分)")


def put_b(f, b):
    t = Path(str(f) + ".part"); t.write_bytes(b); os.replace(t, f)


if __name__ == "__main__":
    main()
