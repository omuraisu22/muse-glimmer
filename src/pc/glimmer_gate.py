#!/usr/bin/env python3
"""0〜10層 (CPU で「効いている部品だけ」計算する層) の、ゲートの1bit版を作り直す。
今までの1bit版は、重みの符号そのまま。ここでは、入力の動き方を見て、1列ずつ決めながら、出た誤差をまだ決めていない列に回す (GPTQ と同じやり方)。使わない列の分も、使う列に引き受けさせる。
層ごとに、使う列の数と候補の数をいろいろ試して、見のがす分が TR_MISS (動きの大きさの2乗で量った割合) 以下になる中で、一番速いものを選ぶ。
速さの目安は本物の記録から: 見渡し 0.092us/列、正確なゲート 0.133us/候補 (1層ぶん)。結果: loop/cols-<TR_NAME>.bin (MUSECOL2、src/dll/muse_ffn.c が MUSE_FFN_COLS で読む)"""
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_attr import open_

BASE, FRONT, NAME, MISS = env("TR_BASE", "V200"), env("TR_FRONT", "e7"), env("TR_NAME", "g1"), float(env("TR_MISS", "0.002"))
DS, TA, TB = [int(x) for x in env("TR_DS", "1024,1536,2048,2560,3072,3584,4096").split(",")], .0919, .1325


def one_bit(U, H, s, damp):
    """U (行×列) を ±1 × 行の倍率 s にする。H: 列どうしの動き方 (列の倍率を掛けたもの)"""
    D = len(H); k = (-H.diagonal()).argsort(); h = H[k][:, k]; V = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h + damp * h.diagonal().mean() * torch.eye(D, device=DEV))), upper=True); w, q = U[:, k].clone(), torch.empty(U.shape, device=DEV)
    for i in range(0, D, 128):
        j = min(D, i + 128); er = torch.empty((len(w), j - i), device=DEV)
        for b in range(i, j):
            v = torch.where(w[:, b] >= 0, 1., -1.); q[:, b] = v; x = (w[:, b] - v * s) / V[b, b]; er[:, b - i] = x; w[:, b:j] -= torch.outer(x, V[b, b:j])
        if j < D:
            w[:, j:] -= er @ V[i:j, j:]
    o = torch.empty_like(q); o[:, k] = q; return o


def bits(Q):  # F×D の ±1 → 32行ずつ、列8個ぶんを1バイトに
    F_, D = Q.shape; b = (Q >= 0).view(F_ // 32, 32, D // 8, 8).to(torch.uint8); return sum(b[..., i] << i for i in range(8)).transpose(1, 2).contiguous().cpu().numpy().tobytes()


def main():
    begin(); from glimmer_calib import mix
    z = np.load(DATA); keep, tiny = z["keep"], int(env("V2_TEST", "0")) > 0; T8 = Gguf(Q8); A = open_(BASE, T8); t0 = time.time(); S = Sparse(SPARSE, OUT / f"est-{FRONT}.pt" if FRONT else None); LS = sorted(S.l)[:int(env("TR_N", "11"))]
    tr = mix(int(env("TR_TOKENS", "110000")), 1, tiny)[0]; te = [Docs(z, "cal", pick=np.arange(3) if tiny else np.arange(0, 123, 3))]; Ds = [tr, *te]; pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep)); uni = np.unique(np.concatenate([d.ids.ravel() for d in Ds])); small = A.t["token_embd.weight"][0][1] == len(keep)
    tab = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni); X = [d.embed(tab) for d in Ds]; del tab; free(); nm = lambda l, x: f"blk.{l}.{x}.weight"; old = {}
    f = Path(str(SPARSE) + ".cols")
    if f.exists():  # 今の1bit版 (くらべる用)
        b = f.read_bytes(); _, n, *_ = struct.unpack_from("<8s4I", b); at = 24
        for _ in range(n):
            l, D = struct.unpack_from("<2I", b, at); ix = np.frombuffer(b, np.int32, D, at + 8).copy(); q = np.frombuffer(b, np.float32, 3 * NF, at + 8 + 4 * D).reshape(3, NF).copy(); at += 8 + 4 * D + 12 * NF; old[l] = D, torch.from_numpy(ix).long().to(DEV), torch.from_numpy(q).to(DEV)
    say(f"ゲートの1bit版を作り直します ({BASE}、{len(LS)}層)。手がかり {int(tr.n.sum())}語、確かめ {int(te[0].n.sum())}語、見のがし {MISS * 100:.2f}% まで"); o = ROOT / "loop" / f"cols-{NAME}.bin"; J = {}; T_ = [0., 0.]
    with open(str(o) + ".part", "wb") as out:
        out.write(struct.pack("<8s4I", b"MUSECOL2", len(LS), E, NF, 0))
        for l in range(max(LS) + 1):
            g = norms(A, l); w = {x: A.w(nm(l, x)).to(BF) for x in AT}
            for Y in X:
                for k in range(len(Y)):
                    Y[k] = att(Y[k].to(DEV).float(), g, w).to(BF).to("cpu")
            del w; G = A.w(nm(l, "ffn_gate")).float(); zs = S.load(l); gt, sc = zs["gt"].float(), zs["sc"].float(); yy = lambda i: ((rms(Y_.to(DEV).float()) * g["ffn_norm"])[Ds[i].use(k, 20)] for k, Y_ in enumerate(X[i])); mu = G.mean(0); W = G - mu; cr = (W ** 2).mean(0).sqrt(); H, n = torch.zeros((E, E), device=DEV), 0
            for y in yy(0):
                H.addmm_(y.T, y); n += len(y)
            H /= n; order = (-(H.diagonal() * cr ** 2)).argsort(); best = None; msg = []; TE = list(yy(1))

            def judge(Q, ix, c, q=None):
                """候補の数と見のがしの関係。q: 倍率・ずれ・ばらつきが決まっているとき (今の1bit版)"""
                if q is None:  # 手がかりの文章で、行ごとの倍率とずれを決める
                    s = [0.] * 5; m = 0
                    for y in yy(0):
                        y = y[::3]; e, v = (y[:, ix] * c) @ Q.T, y @ W.T; s = [a + b.sum(0) for a, b in zip(s, (e, v, e * e, e * v, v * v))]; m += len(y)
                    me, mv = s[0] / m, s[1] / m; ts = (s[3] / m - me * mv) / (s[2] / m - me ** 2).clamp_min(1e-20); bi = mv - ts * me; sd = ((s[4] / m - mv ** 2) - ts * (s[3] / m - me * mv)).clamp_min(1e-12).sqrt(); q = torch.stack((ts, bi, sd))
                edge = torch.linspace(-6, 6, 241, device=DEV); cn, ms, tot, non, N = torch.zeros(242, device=DEV), torch.zeros(242, device=DEV), 0., 0, 0
                for y in TE:
                    v = y @ G.T; on = v >= gt; p = ((y[:, ix] * c) @ Q.T * q[0] + q[1] + (y @ mu)[:, None] - gt) / q[2]; b = torch.bucketize(p, edge).view(-1); cn += torch.bincount(b, minlength=242); u = ((F.silu(v) * sc) ** 2 * on).view(-1); ms.index_add_(0, b, u); tot += float(u.sum()); non += int(on.sum()); N += on.numel()
                return q, edge, 1 - cn.cumsum(0)[:-1] / N, ms.cumsum(0)[:-1] / tot, non / N  # しきい値 edge のときの、候補の割合と、見のがし
            if l in old:  # 今のもの
                D, ix, q = old[l]; c = cr[ix]; r = judge(torch.where(W[:, ix] >= 0, 1., -1.), ix, c, q); i = int((r[1] - 0).abs().argmin()); t_ = D * TA + float(r[2][i]) * NF * TB; T_[0] += t_; msg.append(f"今 {D}列 候補 {100 * float(r[2][i]):.1f}% 見のがし {100 * float(r[3][i]):.2f}% {t_:.0f}us")
            if l in LS:
                for D in DS:
                    ix = order[:D].sort()[0]; h = H[ix][:, ix]; L = torch.linalg.cholesky(h + .03 * h.diagonal().mean() * torch.eye(D, device=DEV)); rest = torch.ones(E, dtype=torch.bool, device=DEV); rest[ix] = False; W2 = W[:, ix] + torch.cholesky_solve((W[:, rest] @ H[rest][:, ix]).T, L).T; c = (W2 ** 2).mean(0).sqrt(); U = W2 / c
                    Q = one_bit(U, h * c[:, None] * c, U.abs().mean(1) * float(env("TR_A", "1.1")), float(env("TR_DAMP", "0.1"))); r = judge(Q, ix, c); ok = (r[3] <= MISS).nonzero(); i = int(ok[-1]) if len(ok) else 0; t_ = D * TA + float(r[2][i]) * NF * TB; J.setdefault(l, {})[D] = [float(r[2][i]), float(r[3][i]), t_, [round(float(v), 5) for v in r[3][::20]], [round(float(v), 4) for v in r[2][::20]]]
                    if best is None or t_ < best[0]:
                        best = t_, D, ix.cpu(), r[0].cpu(), float(r[1][i]), c.cpu(), bits(Q), float(r[2][i]), float(r[3][i]), r[4]
                    del Q, U, W2, L, h; free()
                t_, D, ix, q, m, c, B, a1, a2, a3 = best; T_[1] += t_; q[1] -= m * q[2]; assert len(B) == D * NF // 8  # 余裕 0.0 のとき、ちょうど選んだしきい値になるように
                out.write(struct.pack("<2I", l, D) + ix.numpy().astype("<i4").tobytes() + q.numpy().astype("<f4").tobytes() + mu.cpu().numpy().astype("<f4").tobytes() + c.numpy().astype("<f4").tobytes() + B); msg.append(f"→ 新しく {D}列 候補 {100 * a1:.1f}% 見のがし {100 * a2:.2f}% {t_:.0f}us (本当に選ぶ部品 {100 * a3:.1f}%)")
            say(f"  {l}層 " + "、".join(msg) + f"  ({time.time() - t0:.0f}秒、{vram()})"); del G, W, H, TE; free()
            w = {x: A.w(nm(l, x)).to(BF) for x in FF}
            for D_, Y in zip(Ds, X):
                for k in range(len(Y)):
                    Y[k] = ffn(Y[k].to(DEV).float(), g, w, zs, D_.ans(k)).to(BF).to("cpu")
            del w, zs; free(); put(ROOT / "loop" / f"cols-{NAME}.json", json.dumps(J))
    os.replace(str(o) + ".part", o); say(f"できました: {o.name}  見渡しとゲートの時間の目安 {T_[0]:.0f}us → {T_[1]:.0f}us")


if __name__ == "__main__":
    main()
