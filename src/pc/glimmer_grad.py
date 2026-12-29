#!/usr/bin/env python3
"""FFN の重みの誤差が、最後の答えにどれだけ効くかを集める (glimmer_make.py の TR_GRAD で使う)。
文章を読ませ、答えの単語をモデルの確率どおりに1つ選び、その確率の対数からさかのぼって、gate・up・down の出口での傾き g を求める。
残すもの: 行ごとの重さ (g^2 の合計。1つの文章に引っぱられすぎないよう、文章ごとに大きさをならす)、単語ごとの重さ (g^2 の行の合計)。
行どうしの関係は、256行の中ではほぼ0だったので使わない。結果: glimmer/v2/grad-<名前>.pt。途中で止めても続きから始まる。"""
from glimmer_core import *
from glimmer_eval import find
import glimmer_learn as gl
from glimmer_learn import AHEAD, POOL, Lin0, Mat, PARTS, layer, nm

BASE, NAME = env("TR_BASE", "V132"), env("TR_NAME", "g1")
NTR = int(env("TR_DOCS", "240"))  # 学習用の文章から何本足すか
L0, BS = int(env("TR_L0", "12")), 4
gl.BASE = BASE


def main():
    begin()
    A, T8 = Gguf(find(BASE)), Gguf(Q8)
    z, zt = np.load(DATA), np.load(gl.TRAIN)
    keep = z["keep"]
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep))
    small = A.t["token_embd.weight"][0][1] == len(keep)
    tiny = int(env("V2_TEST", "0")) > 0
    Ds = [Docs(z, "cal", BS, np.arange(4) if tiny else None)] + ([Docs(zt, "tr", BS, np.arange(4 if tiny else NTR))] if NTR else [])
    todo = [(j, k) for j, D in enumerate(Ds) for k in range(len(D.b))]
    G_ = {l: norms(A, l) for l in range(LAYERS)}
    say(f"答えへの効き方を集めます ({BASE}、{L0}〜{LAYERS - 1}層、文章 {sum(len(D.n) for D in Ds)}本)。はじめに重みを読みやすい形にします")
    W = {(l, x): Mat(A, nm(l, x), l < 12 and x in FF) for l in range(LAYERS) for x in AT + FF}
    O, on = head(T8, keep).cpu(), A.w("output_norm.weight"); free()
    uni = np.unique(np.concatenate([D.ids.ravel() for D in Ds]))
    e = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni)
    X = [D.embed(e) for D in Ds]
    del e; free()
    f = OUT / f"grad-{NAME}.part.pt"
    n_cal = len(Ds[0].n)
    R = torch.load(f, map_location="cpu") if f.exists() else dict(done=0, row={(l, x): torch.zeros(A.t[nm(l, x)][0][1], dtype=torch.float64) for l in range(L0, LAYERS) for x in FF},
                                                                  tok={(l, x): torch.zeros((n_cal, Ds[0].ids.shape[1])) for l in range(L0, LAYERS) for x in FF})
    order = [(l, kind) for l in range(LAYERS) for kind in ("att", "ffn")]
    names = {"att": AT, "ffn": FF}

    def get(i, step):  # i 番目の部品の重み。次の部品は先に読み始める
        l, kind = order[i]
        w = {x: W[l, x].get(None) for x in names[kind]}
        if 0 <= i + step < len(order):
            l2, k2 = order[i + step]
            for x in names[k2]:
                if W[l2, x] not in AHEAD:
                    AHEAD[W[l2, x]] = POOL.submit(W[l2, x].read)
        return w
    t0, d0 = time.time(), R["done"]
    for c in range(R["done"], len(todo)):
        j, k = todo[c]
        D = Ds[j]; idx, L = D.b[k]
        torch.manual_seed(1000 + c)
        x, H = X[j][k].to(DEV).float(), []
        for i, (l, kind) in enumerate(order):
            w = get(i, 1)
            H.append(x.to(BF).cpu() if l >= L0 else None); x = layer(kind, x, G_[l], w, {})
            del w
        AHEAD.clear()
        pt = torch.arange(L, device=DEV)[None]
        p, n = (torch.as_tensor(v[idx], device=DEV)[:, None] for v in (D.p, D.n))
        mk = (pt >= p - 1) & (pt < n - 1)
        xs, gz, Og = x[mk], [], O.to(DEV)
        for i in range(0, len(xs), 256):
            with torch.enable_grad():
                u = xs[i:i + 256].detach().requires_grad_()
                q = logp(lin(rms(u) * on, Og))
                y = torch.multinomial(q.detach().exp(), 1)
                gz.append(torch.autograd.grad(q.gather(1, y).sum(), u)[0])
        gx = torch.zeros_like(x); gx[mk] = torch.cat(gz)
        del x, xs, gz, u, q, y, Og; free()
        m = pt < n - 1
        doc = torch.arange(len(idx), device=DEV)[:, None].expand(-1, L)[m]
        for i in reversed(range(len(order))):
            l, kind = order[i]
            if l < L0:
                break
            w = get(i, -1)
            with torch.enable_grad():
                x1 = H[i].to(DEV).float().requires_grad_(); H[i] = None
                g = G_[l]
                if kind == "ffn":
                    y = rms(x1) * g["ffn_norm"]
                    a, u = Lin0.apply(y, w["ffn_gate"]), Lin0.apply(y, w["ffn_up"])
                    d = Lin0.apply(F.silu(a) * u, w["ffn_down"])
                    o, v = x1 + rms(d, 1e-8) * g["post_ffw_norm"], [x1, a, u, d]
                else:
                    o, v = layer(kind, x1, g, w, {}), [x1]
            r = torch.autograd.grad(o, v, gx)
            gx = r[0]
            for x, q in zip(FF, (r[1], r[2], r[3]) if kind == "ffn" else ()):
                q = q[m].float() ** 2  # 単語 × 行
                a = q.sum(1)
                s = torch.zeros(len(idx), device=DEV).index_add_(0, doc, a)  # 文章ごとの合計
                R["row"][l, x] += (q / s[doc].clamp_min(1e-30).sqrt()[:, None]).sum(0).double().cpu()
                if j == 0:
                    t = torch.zeros((len(idx), L), device=DEV); t[m] = a
                    R["tok"][l, x][torch.from_numpy(idx), :L] = t.cpu()
            del w, x1, r, o, v
        AHEAD.clear()
        R["done"] = c + 1
        if c % 5 == 4 or c == len(todo) - 1:
            save(R, f)
            say(f"  {c + 1}/{len(todo)}  (あと約{(time.time() - t0) / (c + 1 - d0) * (len(todo) - c - 1) / 60:.0f}分、{vram()})")
    R["row"] = {k: v.float() for k, v in R["row"].items()}
    R["mid"] = {k: float(v[v > 0].median()) for k, v in R["tok"].items()}
    save(R, OUT / f"grad-{NAME}.pt")
    try:
        f.unlink()
    except OSError:
        pass
    say("行の重さのかたより (平均/幾何平均): " + "、".join(f"{l}層 " + " ".join(f"{x[4:]} {float(R['row'][l, x].mean() / R['row'][l, x].clamp_min(1e-30).log().mean().exp()):.1f}" for x in FF) for l in range(L0, LAYERS, 8)))
    for q in {m.f for m in W.values()}:  # 読みやすい形にした重み (約9GB) を片づける
        try:
            q.unlink()
        except OSError:
            pass
    say(f"できました: grad-{NAME}.pt")


if __name__ == "__main__":
    main()
