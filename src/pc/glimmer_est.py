#!/usr/bin/env python3
"""部品しぼり (0〜10層で、効いている部品だけ計算する) の「残りの見積もり」を作り直す。
見積もり: 入力 y (6656個) を R個の数に縮めて (P)、そこから出力の足りない分を出す (M)。
目標は、同じ入力を元のモデル (Q8_0) の FFN に入れたときの出力。前の層までのずれを取り戻そうとはしない (V120 の失敗)。
縮め方 P も、足りない分を一番よく当てられるように選び直す (縮小ランク回帰)。
結果: glimmer/v2/est-<名前>.pt、DLL 用の <名前>.fix (MUSEFIX2)、loop/est-result.json"""
import struct as st_
from glimmer_core import *
from glimmer_eval import find

BASE, NAME, RANK = env("TR_BASE", "V132"), env("TR_NAME", "e1"), int(env("TR_RANK", "512"))
NTR = int(env("TR_DOCS", "360"))  # 学習用の文章から何本使うか (手がかり用の123本に足す)
RES = ROOT / "loop" / "est-result.json"
TRAIN = Path(env("TR_TRAIN", str(ROOT / "loop" / "glimmer-train2.npz")))
RIDGE = [float(x) for x in env("TR_RIDGE", "0.003,0.03,0.3").split(",")]
RANKS = sorted({RANK, 512, 1024, 1536, 2048})
BB = 4096


def int8(w):
    s = w.abs().amax(1).clamp_min(1e-20) / 127
    return (w / s[:, None]).round().clamp(-127, 127).to(torch.int8), s


def write_fix(C, f):  # DLL が読む形: "MUSEFIX2", 層数, E, F, 0 → 層ごとに 層番号, R, out E, con E, ms R, ps R, M (R x E), P (R x E)
    with open(str(f) + ".part", "wb") as o:
        o.write(st_.pack("<8s4I", b"MUSEFIX2", len(C), E, NF, 0))
        for l, c in C.items():
            o.write(st_.pack("<2I", l, len(c["ms"])))
            for k in ("out", "con", "ms", "ps"):
                o.write(c[k].cpu().numpy().astype("<f4").tobytes())
            for k in ("M", "P"):
                o.write(c[k].cpu().contiguous().numpy().tobytes())
    os.replace(str(f) + ".part", f)


def main():
    begin()
    z, zt = np.load(DATA), np.load(TRAIN)
    keep = z["keep"]
    A, T8, sp = Gguf(find(BASE)), Gguf(Q8), Sparse(SPARSE)
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep))
    tiny = int(env("V2_TEST", "0")) > 0
    n_ = 6 if tiny else None
    fits = [Docs(z, "cal", pick=np.arange(n_) if tiny else None), Docs(zt, "tr", pick=np.arange(n_ or NTR))]
    val, ev = Docs(z, "val", pick=np.array([0, 9]) if tiny else None), Docs(z, "ev", pick=np.array([0, 20]) if tiny else None)
    small = A.t["token_embd.weight"][0][1] == len(keep)
    D_ = fits + [val, ev]
    uni = np.unique(np.concatenate([d.ids.ravel() for d in D_]))
    tab = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni)
    XS = [d.embed(tab) for d in D_]
    del tab
    say(f"部品しぼりの見積もりを作り直します ({BASE}、縮める数 {RANK}、文章 {sum(len(d.n) for d in fits)}本)")
    C, R_, nm = {}, {}, lambda l, x: f"blk.{l}.{x}.weight"
    ck = OUT / f"est-{NAME}.part.pt"
    if ck.exists():
        C, R_ = torch.load(ck)

    def each(ds):  # (y, 使うところ) を順に
        for D, S in ds:
            for i in range(len(S)):
                yield D, S, i

    last = min(max(sp.l) + 1, LAYERS)
    for l in range(LAYERS):
        t0, g = time.time(), norms(A, l)
        w = {x: A.w(nm(l, x)).to(BF) for x in AT}
        ds = list(zip(D_, XS)) if l < last else list(zip(D_[2:], XS[2:]))
        for D, S, i in each(ds):
            S[i] = att(S[i].to(DEV).float(), g, w).to(BF).to("cpu")
        del w; free()
        w = None
        load = lambda: {x: (dense_(A, nm(l, x)) if l >= last else A.w(nm(l, x)).to(BF)) for x in FF}
        s = sp.load(l) if l in sp.l else None
        if s is not None and l not in C:
            fn, pn, gate = g["ffn_norm"], g["post_ffw_norm"], A.w(nm(l, "ffn_gate")).to(BF)
            w8 = {x: decode(T8.raw(nm(l, x)), *T8.t[nm(l, x)][:2]).to(BF) for x in FF}
            out = s["out"]

            def parts(D, S, i, m):  # 入力 y、元のモデルの出力 t、正確に計算する分 k
                y = (rms(S[i].to(DEV).float()) * fn)[m]
                for j in range(0, len(y), BB):
                    v = y[j:j + BB]
                    t = lin(mid(v, w8), w8["ffn_down"])
                    yield v, t, Sparse.core(s, v, gate) * out
            Syy, Syt = torch.zeros((E, E), device=DEV), torch.zeros((E, E), device=DEV)
            sy, stt, sw, cnt = torch.zeros(E, device=DEV), torch.zeros(E, device=DEV), 0., 0
            for D, S, i in each(ds[:2]):
                for y, t, k in parts(D, S, i, D.use(i) | (D.ans(i) & D.use(i, 0))):
                    a = torch.rsqrt((t ** 2).mean(-1, keepdim=True) + 1e-20)
                    yw, rw = y * a, (t - k) * a
                    Syy.addmm_(yw.T, yw); Syt.addmm_(yw.T, rw)
                    a2 = a * a
                    sy += (y * a2).sum(0); stt += ((t - k) * a2).sum(0); sw += float(a2.sum()); cnt += len(y)
            my, mt = sy / sw, stt / sw
            Syy -= torch.outer(sy, my); Syt -= torch.outer(sy, mt)
            # 確認用の文章 (選ぶ用) での値を先に出しておく
            Yv, Tv, Kv = zip(*[tuple(v.cpu() for v in q) for D, S, i in each(ds[2:3]) for q in parts(D, S, i, D.ans(i) & D.use(i, 0))])
            Yv, Tv, Kv = torch.cat(Yv), torch.cat(Tv), torch.cat(Kv)
            del w8, gate; free()

            def err(rest):  # 次の層へ足す分が、元のモデルとどれだけ違うか
                e = [0., 0.]
                for j in range(0, len(Yv), BB):
                    t, k = Tv[j:j + BB].to(DEV), Kv[j:j + BB].to(DEV)
                    a, b = rms(t, 1e-8) * pn, rms(k + rest(Yv[j:j + BB].to(DEV)), 1e-8) * pn
                    e[0] += float(((a - b) ** 2).sum()); e[1] += float((a ** 2).sum())
                return e[0] / e[1]
            r = {"今": err(lambda y: ((y @ s["P"].T) @ s["M"] + s["con"]) * out), "なし": err(lambda y: s["con"] * out)}
            sc = Syy.diagonal().mean()
            lam, Q = torch.linalg.eigh(Syy / sc)
            del Syy; free()
            H = (Q.T @ (Syt * pn)) / sc  # 固有ベクトルの座標での、入力と (重みつきの) 目標の関係
            del Syt
            best = None
            for al in RIDGE:
                d = 1 / (lam.clamp_min(0) + al)
                U = H * d.sqrt()[:, None]
                _, V = torch.linalg.eigh(U.T @ U)
                V = V.flip(1)[:, :max(RANKS)]
                B = Q @ (H * d[:, None]) @ V  # E x R
                full = B.T, V.T / pn
                for k in RANKS:
                    p, m = B[:, :k].T, V[:, :k].T / pn
                    e = err(lambda y: ((y - my) @ p.T) @ m + mt)
                    r[f"R{k} 強さ{al}"] = e
                    if k == RANK and (best is None or e < best[0]):
                        best = e, p.clone(), m.clone(), al
                del U, V, B, full; free()
            del Q, H, lam; free()
            _, p, m, al = best
            c = {"out": out.clone(), "con": (mt - (my @ p.T) @ m) / out}
            # P の行の大きさをそろえてから 8bit に
            c["P"], c["ps"] = int8(p); c["M"], c["ms"] = int8(m / out)
            c = {k: v.cpu() for k, v in c.items()}
            Sparse.put(s, c)
            r["8bitにしたもの"] = err(lambda y: ((y @ s["P"].T) @ s["M"] + s["con"]) * out)
            C[l], R_[l] = c, r
            save((C, R_), ck)
            say(f"  {l}層  元のモデルとの違い  今 {100 * r['今']:.2f}% → {100 * r['8bitにしたもの']:.2f}%  (見積もりなし {100 * r['なし']:.2f}%、" +
                "、".join(f"R{k} {100 * min(r[f'R{k} 強さ{a}'] for a in RIDGE):.2f}%" for k in RANKS) + f"、強さ {al}、{cnt}語、{time.time() - t0:.0f}秒、{vram()})")
            del Yv, Tv, Kv, p, m, best; free()
        elif s is not None:
            Sparse.put(s, C[l])
        w = load()
        for D, S, i in each(ds):
            S[i] = ffn(S[i].to(DEV).float(), g, w, s, D.ans(i) if s is not None else None).to(BF).to("cpu")
        del w, s; free()
        if l == last - 1:
            XS[0] = XS[1] = None
            save(C, OUT / f"est-{NAME}.pt"); write_fix(C, ROOT / "loop" / f"est-{NAME}.fix")
        if l >= last and l % 13 == 12:
            print(f"  {l + 1}/{LAYERS}層", flush=True)
    T = torch.load(OUT / "teacher.pt")
    O, on = head(T8, keep), A.w("output_norm.weight")
    rv, re = score(val, XS[2], T["val"], on, O, pos=pos), score(ev, XS[3], T["ev"], on, O, pos=pos)
    say(f"{BASE}＋見積もり {NAME} (R={RANK})  選ぶ用のずれ {rv[:, 0].mean():.4f}  採点用 {show(re, ev.ja)}")
    J = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    J[NAME] = {"もと": BASE, "R": RANK, "層ごと": R_, "選ぶ用": rv.tolist(), "文章ごと": re.tolist()}
    put(RES, json.dumps(J, ensure_ascii=False, indent=1))
    try:
        ck.unlink()
    except OSError:
        pass


def dense_(A, n):
    from glimmer_eval import load
    return load(A, n)


if __name__ == "__main__":
    main()
