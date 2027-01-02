#!/usr/bin/env python3
"""重み1枚ごとに、「その圧縮の誤差だけで、最後の答えがどれだけずれるか」を見積もる。
元のモデルで文章を流し、答えの単語をくじ引きして、後ろ向きに「どの方向のずれが答えに効くか」を求める。
重みの誤差が作るずれ (新しい重みの出力 - 元の重みの出力) と、その方向との内積の2乗の半分が、ずれ (KL) の見積もりになる。
結果は loop/sens-result.json。途中の状態は glimmer/v2/sens-x.bin (約13GB。終わったら消す)。"""
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_eval import find, load

K = int(env("TR_DRAWS", "4"))  # くじ引きの回数
RES = ROOT / "loop" / env("TR_RES", "sens-result.json")
TMP = Path(env("SENS_TMP", str(OUT / "sens-x.bin")))


def main():
    begin()
    t0 = time.time()
    T8 = Gguf(Q8)
    def open_(k):
        if (OUT / k).is_dir() and any((OUT / k).glob("blk.*")):  # 作り直した重みだけを調べる (ほかは TR_BASE と同じ)
            import glimmer_remake as re_, glimmer_lab as lab
            from glimmer_ora import hadamard
            from types import SimpleNamespace as NS
            lab.HAD = hadamard(DEV); re_.signs(); enc = re_.Enc(); m = Gguf(find(env("TR_BASE", "V141")))
            m.take = {f.name for f in (OUT / k).glob("blk.*")}; m.other = NS(w=lambda nm: re_.reopen(enc, OUT / k / nm))
            return m
        if k != "ORA19":
            return Gguf(find(k))
        from glimmer_ora import Ora
        return Ora(Path(r"D:\MuseWorkspace\ora19"), T8, DEV, decode)
    M = {k: open_(k) for k in env("TR_LIST", "V130,V110").split(",")}  # 誤差を調べるモデル
    A = next(iter(M.values()))
    z = np.load(DATA)
    keep = z["keep"]
    D = Docs(z, "ev", pick=np.array([0, 1, 20, 21]) if int(env("V2_TEST", "0")) else None)
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep))
    uni = np.unique(D.ids)
    X = D.embed(table([(T8, i) for i in uni], uni))
    at = np.concatenate([[0], np.cumsum([x.shape[0] * x.shape[1] for x in X])]).astype(np.int64)
    mm = np.memmap(TMP, np.int16, "w+", shape=(LAYERS, int(at[-1]), E))
    ex = ThreadPoolExecutor(1)
    read = lambda l: {x: T8.raw(f"blk.{l}.{x}.weight") for x in AT + FF}
    sp = Sparse(SPARSE)
    nm = lambda l, x: f"blk.{l}.{x}.weight"
    say(f"重み1枚ごとの効き方を調べます (文章{len(D.n)}本、くじ引き{K}回、約15分)")
    nxt = ex.submit(read, 0)
    for l in range(LAYERS):  # 前向き (元のモデル)
        raw = nxt.result(); nxt = ex.submit(read, l + 1 if l + 1 < LAYERS else l)
        g = norms(A, l)
        for k, x in enumerate(X):
            mm[l, at[k]:at[k + 1]] = x.view(torch.int16).view(-1, E).numpy()
        for names, fn in ((AT, att), (FF, ffn)):
            w = {x: decode(raw.pop(x), *T8.t[nm(l, x)][:2]).to(BF) for x in names}
            for k in range(len(X)):
                X[k] = fn(X[k].to(DEV).float(), g, w).to(BF).to("cpu")
            del w; free()
        if l % 13 == 12:
            say(f"  前向き {l + 1}/{LAYERS}層 {time.time() - t0:.0f}秒")
    O, on = head(T8, keep), A.w("output_norm.weight")
    G_ = []  # 組ごとの、くじ引き×文章×単語×6656
    torch.manual_seed(5)
    for k, (idx, L) in enumerate(D.b):
        o = torch.zeros((K, len(idx), L, E), dtype=BF)
        for j, i in enumerate(idx):
            a, n = int(D.p[i]) - 1, int(D.n[i]) - 1
            for s in range(a, n, 128):
                e = min(n, s + 128)
                with torch.enable_grad():
                    u = X[k][j, s:e].to(DEV).float().requires_grad_()
                    q = logp(lin(rms(u) * on, O))
                    y = torch.multinomial(q.detach().exp(), K, replacement=True)
                    for d in range(K):
                        o[d, j, s:e] = torch.autograd.grad(q.gather(1, y[:, d:d + 1]).sum(), u, retain_graph=d < K - 1)[0].to(BF).cpu()
        G_.append(o)
    del O, X; free()
    C = {m: {} for m in [*M, "部品しぼり"]}  # モデル → 重み → [文章ごと × くじ引き]
    nxt, t1 = ex.submit(read, LAYERS - 1), time.time()
    for l in reversed(range(LAYERS)):
        raw = nxt.result(); nxt = ex.submit(read, max(0, l - 1))
        g = norms(A, l)
        w = {x: decode(raw.pop(x), *T8.t[nm(l, x)][:2]).to(BF) for x in AT}
        mid_ = []  # 注意のあと (FFN の前)
        for k, (idx, L) in enumerate(D.b):
            x = torch.from_numpy(np.array(mm[l, at[k]:at[k + 1]])).view(BF).view(len(idx), L, E)
            mid_.append((x, att(x.to(DEV).float(), g, w).to(BF).to("cpu")))
        for names in (FF, AT):
            if names is FF:
                wa, w = w, {x: decode(raw.pop(x), *T8.t[nm(l, x)][:2]).to(BF) for x in FF}
                wa = {x: v.cpu() for x, v in wa.items()}
            else:
                w = {x: v.to(DEV) for x, v in wa.items()}
            differ = lambda m, x: nm(l, x) in M[m].take if hasattr(M[m], "take") else M[m] is A or Path(M[m].path).is_dir() or M[m].t[nm(l, x)][1] != A.t[nm(l, x)][1] or x in FF and A.t[nm(l, x)][1] == 16
            S = {m: {x: load(M[m], nm(l, x)) for x in names if differ(m, x)} for m in M}  # 1つ目のモデルと同じ重みは調べない
            zs = sp.load(l) if names is FF and l in sp.l else None
            for m in M:
                for x in S[m]:
                    C[m][nm(l, x)] = np.zeros((len(D.n), K))
            if zs is not None:
                C["部品しぼり"][nm(l, "ffn")] = np.zeros((len(D.n), K))
            for k, (idx, L) in enumerate(D.b):
                x0 = mid_[k][0 if names is AT else 1].to(DEV).float()
                I, U = {}, {}
                with torch.enable_grad():
                    x0.requires_grad_()

                    def f(n, y):
                        I[n], U[n] = y.detach(), lin(y, w[n])
                        return U[n]
                    if names is FF:
                        y = rms(x0) * g["ffn_norm"]
                        o = f("ffn_down", F.silu(f("ffn_gate", y)) * f("ffn_up", y))
                        r = x0 + rms(o, 1e-8) * g["post_ffw_norm"]
                    else:
                        B, T = x0.shape[:2]
                        Y = rms(x0) * g["attn_norm"]
                        R = rope if g["rope"] else (lambda v: v)
                        q = R(rms(f("attn_q", Y).view(B, T, 32, 128).transpose(1, 2)) * g["attn_q_norm"])
                        kk = R(rms(f("attn_k", Y).view(B, T, 2, 128).transpose(1, 2)) * g["attn_k_norm"])
                        v = f("attn_v", Y).view(B, T, 2, 128).transpose(1, 2)
                        o = F.scaled_dot_product_attention(q, kk.repeat_interleave(16, 1), v.repeat_interleave(16, 1), is_causal=True)
                        o = o.transpose(1, 2).reshape(B, T, 4096) * torch.sigmoid(f("attn_gate", Y))
                        r = x0 + rms(f("attn_output", o), 1e-8) * g["post_attention_norm"]
                dl = {(m, x): lin(I[x], S[m][x]) - U[x].detach() for m in M for x in S[m]}
                if zs is not None:
                    dl["部品しぼり", "ffn"] = (Sparse.run(zs, I["ffn_gate"], load(A, nm(l, "ffn_gate"))) - U["ffn_down"].detach()) * D.ans(k)[..., None]
                for d in range(K):
                    gs = torch.autograd.grad(r, [x0, *U.values()], G_[k][d].to(DEV).float(), retain_graph=d < K - 1)
                    gu = dict(zip(U, gs[1:]))
                    for (m, x), e in dl.items():
                        C[m][nm(l, x)][idx, d] = (e * gu["ffn_down" if x == "ffn" else x]).sum((1, 2)).double().cpu().numpy()
                    G_[k][d] = gs[0].to(BF).cpu()
                del r, o, I, U, dl, gs, gu, x0
            del w, S, zs; free()
        del mid_
        if l % 4 == 0:
            say(f"  後ろ向き {LAYERS - l}/{LAYERS}層 (あと約{(time.time() - t1) / (LAYERS - l) * l / 60:.0f}分、{vram()})")
    del mm
    try:
        TMP.unlink()
    except OSError:
        pass
    n = (D.n - D.p).astype(float)
    kl = lambda c: (c ** 2).mean(1) / 2 / n  # 文章ごとの、答え1単語あたりのずれの見積もり
    R = {"日本語か": D.ja.tolist(), "重み": {m: {x: kl(c).tolist() for x, c in v.items()} for m, v in C.items()}, "生": {m: {x: c.tolist() for x, c in v.items()} for m, v in C.items()}, "単語の数": n.tolist()}
    put(RES, json.dumps(R, ensure_ascii=False))
    ja = D.ja
    for m, v in C.items():
        by = {}
        for x, c in v.items():
            by.setdefault(x.split(".")[2], []).append(kl(c))
        say(f"{m}: " + "  ".join(f"{a} {np.sum(b, 0)[ja].mean():.4f}/{np.sum(b, 0)[~ja].mean():.4f}" for a, b in by.items()) + "  (日本語/英語・コード)")
    say(f"調べ終わりました ({(time.time() - t0) / 60:.0f}分)")


if __name__ == "__main__":
    main()
