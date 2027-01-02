#!/usr/bin/env python3
"""今のモデルの本当のずれ (KL) を、重み1枚ごとに分ける。glimmer_sens.py は「その1枚だけが悪いとき」の見積もり、こちらは「全部が重なったとき」の内訳。
圧縮したモデルに文章を流し、本当のずれの傾きを後ろ向きに流して、重み1枚ごとに (その重みの誤差が作るずれ)・(傾き) を足す。全部を足すと、だいたいずれの2倍になる (だから半分にして出す)。
さらに、いつも同じ向きのずれ (かたより) の分と、行ごとの縮みの分を分けて出す。この2つは、足し算1つ・掛け算1つで直せる。
TR_LIST=V141,V160: 調べるモデル。結果は loop/attr-<名前>.json"""
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_eval import find, load

TMP = Path(env("SENS_TMP", str(OUT / "sens-x.bin")))


def open_(k, T8):
    if k == "ORA19":
        from glimmer_ora import Ora
        return Ora(Path(r"D:\MuseWorkspace\ora19"), T8, DEV, decode)
    if (OUT / k).is_dir() and any((OUT / k).glob("blk.*")):  # 作り直したもの
        from glimmer_remake import Patched
        return Patched(OUT / k, Gguf(Q8))
    return Gguf(find(k))


def run(name, T8, z):
    t0, A = time.time(), open_(name, T8)
    keep = z["keep"]; D = Docs(z, "ev", pick=np.array([0, 1, 20, 21]) if int(env("V2_TEST", "0")) else None)
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep)); uni = np.unique(D.ids)
    small = A.t["token_embd.weight"][0][1] == len(keep)
    X = D.embed(table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni))
    at = np.concatenate([[0], np.cumsum([x.shape[0] * x.shape[1] for x in X])]).astype(np.int64)
    mm = np.memmap(TMP, np.int16, "w+", shape=(LAYERS, int(at[-1]), E))
    nm = lambda l, x: f"blk.{l}.{x}.weight"
    G = [norms(A, l) for l in range(LAYERS)]; G8 = [norms(T8, l) for l in range(LAYERS)]
    T = torch.load(OUT / "teacher.pt")["ev"] if not int(env("V2_TEST", "0")) else [x.clone() for x in X]
    say(f"{name} のずれの内訳を調べます (約10分)")
    ex = ThreadPoolExecutor(1)
    both = lambda l, names: {x: load(A, nm(l, x)) for x in names}
    for l in range(LAYERS):  # 前向き (圧縮したモデル)
        for k, x in enumerate(X):
            mm[l, at[k]:at[k + 1]] = x.view(torch.int16).view(-1, E).numpy()
        for names, fn in ((AT, att), (FF, ffn)):
            w = both(l, names)
            for k in range(len(X)):
                X[k] = fn(X[k].to(DEV).float(), G[l], w).to(BF).to("cpu")
            del w; free()
        if l % 13 == 12:
            print(f"  前向き {l + 1}/{LAYERS}層 {time.time() - t0:.0f}秒", flush=True)
    O, on8, on = head(T8, keep), T8.w("output_norm.weight"), A.w("output_norm.weight")
    G_, kl = [], np.zeros(len(D.n))
    for k, (idx, L) in enumerate(D.b):
        o = torch.zeros((len(idx), L, E), dtype=torch.float32)
        for j, i in enumerate(idx):
            a, n = int(D.p[i]) - 1, int(D.n[i]) - 1
            for s in range(a, n, 256):
                e = min(n, s + 256); t = logp(lin(rms(T[k][j, s:e].to(DEV)) * on8, O))
                with torch.enable_grad():
                    u = X[k][j, s:e].to(DEV).float().requires_grad_(); q = logp(lin(rms(u) * on, O))
                    los = (t.exp() * (t - q)).sum() / (n - a)
                    o[j, s:e] = torch.autograd.grad(los, u)[0].cpu()
                kl[i] += float(los.detach())
        G_.append(o)
    del O, X; free()
    ja = D.ja; C = {}
    say(f"  ずれ 日本語 {kl[ja].mean():.4f}  英語・コード {kl[~ja].mean():.4f}")
    read = lambda l: {x: T8.raw(nm(l, x)) for x in AT + FF}
    nxt, t1 = ex.submit(read, LAYERS - 1), time.time()
    for l in reversed(range(LAYERS)):
        raw = nxt.result(); nxt = ex.submit(read, max(0, l - 1)); g = G[l]
        w = both(l, AT); mid_ = []
        for k, (idx, L) in enumerate(D.b):
            x = torch.from_numpy(np.array(mm[l, at[k]:at[k + 1]])).view(BF).view(len(idx), L, E)
            mid_.append((x, att(x.to(DEV).float(), g, w).to(BF).to("cpu")))
        for names in (FF, AT):
            if names is FF:
                wa = {x: v.cpu() for x, v in w.items()}; del w; free(); w = both(l, FF)
            else:
                w = {x: v.to(DEV) for x, v in wa.items()}
            w8 = {x: decode(raw.pop(x), *T8.t[nm(l, x)][:2]).to(BF) for x in names}
            # 1回目: 誤差の平均 (かたより) と、行ごとの縮み を集める。2回目: 傾きとの内積
            st = {x: [0., 0., 0., 0] for x in names}; keep_ = []
            for k, (idx, L) in enumerate(D.b):
                x0 = mid_[k][0 if names is AT else 1].to(DEV).float(); I, U = {}, {}
                m = torch.from_numpy(np.arange(L)[None] < D.n[idx][:, None]).to(DEV)
                with torch.enable_grad():
                    x0.requires_grad_()

                    def f(n, y):
                        I[n], U[n] = y.detach(), lin(y, w[n])
                        return U[n]
                    if names is FF:
                        y = rms(x0) * g["ffn_norm"]
                        o = f("ffn_down", F.silu(f("ffn_gate", y)) * f("ffn_up", y)); r = x0 + rms(o, 1e-8) * g["post_ffw_norm"]
                    else:
                        B, T_ = x0.shape[:2]; Y = rms(x0) * g["attn_norm"]; R = rope if g["rope"] else (lambda v: v)
                        q = R(rms(f("attn_q", Y).view(B, T_, 32, 128).transpose(1, 2)) * g["attn_q_norm"])
                        kk = R(rms(f("attn_k", Y).view(B, T_, 2, 128).transpose(1, 2)) * g["attn_k_norm"])
                        v = f("attn_v", Y).view(B, T_, 2, 128).transpose(1, 2)
                        o = F.scaled_dot_product_attention(q, kk.repeat_interleave(16, 1), v.repeat_interleave(16, 1), is_causal=True)
                        o = o.transpose(1, 2).reshape(B, T_, 4096) * torch.sigmoid(f("attn_gate", Y))
                        r = x0 + rms(f("attn_output", o), 1e-8) * g["post_attention_norm"]
                gs = torch.autograd.grad(r, [x0, *U.values()], G_[k].to(DEV))
                G_[k] = gs[0].cpu(); gu = dict(zip(U, gs[1:])); q_ = {}
                for x in names:
                    u = lin(I[x], w8[x]); e = U[x].detach() - u; gm_ = gu[x]
                    s = st[x]; s[0] = s[0] + e[m].sum(0); s[1] = s[1] + (e[m] * u[m]).sum(0); s[2] = s[2] + (u[m] ** 2).sum(0); s[3] += int(m.sum())
                    if len(s) == 4:
                        s.append(0.)
                    s[4] = s[4] + (e[m] ** 2).sum()
                    q_[x] = ((e * gm_).sum((1, 2)).double().cpu().numpy(), gm_.sum(1).cpu(), (u * gm_).sum(1).cpu())  # 文章ごと: 全部、傾きの合計 (かたより用)、行ごとの u・傾き (縮み用)
                keep_.append((idx, q_)); del gs, gu, r, o, I, U, x0; free()
            for x in names:
                s = st[x]; b = (s[0] / s[3]).cpu(); al = (s[1] / s[2].clamp_min(1e-20)).cpu(); c = np.zeros((len(D.n), 3))
                for idx, q_ in keep_:
                    a_, gb, gu_ = q_[x]; c[idx, 0] = a_; c[idx, 1] = (gb @ b).double().numpy(); c[idx, 2] = (gu_ @ al).double().numpy()
                C[nm(l, x)] = {"c": (c / 2).tolist(), "かたより": float((b ** 2).sum() / (s[4].cpu() / s[3])), "誤差": float(s[4] / s[2].sum()), "縮み": float(s[1].sum() / s[2].sum())}
            del w, w8, keep_; free()
        del mid_
        if l % 8 == 0:
            say(f"  後ろ向き {LAYERS - l}/{LAYERS}層 (あと約{(time.time() - t1) / (LAYERS - l) * l / 60:.0f}分、{vram()})")
    del mm
    try:
        TMP.unlink()
    except OSError:
        pass
    put(ROOT / "loop" / f"attr-{name}.json", json.dumps({"ずれ": kl.tolist(), "日本語か": ja.tolist(), "重み": C}, ensure_ascii=False))
    S = np.array([v["c"] for v in C.values()]).sum(0)
    f2 = lambda v: f"{v[ja].mean():.4f}/{v[~ja].mean():.4f}"
    say(f"{name}: 内訳の合計 {f2(S[:, 0])}  うち かたより {f2(S[:, 1])}  縮み {f2(S[:, 2])}  (日本語/英語・コード、{(time.time() - t0) / 60:.0f}分)")
    by = {}
    for x, v in C.items():
        by.setdefault(x.split(".")[2], []).append(np.array(v["c"]))
    say("  " + "  ".join(f"{a} {f2(np.sum(b, 0)[:, 0])}" for a, b in by.items()))


def main():
    begin()
    T8, z = Gguf(Q8), np.load(DATA)
    for k in env("TR_LIST", "V141").split(","):
        run(k, T8, z); free()


if __name__ == "__main__":
    main()
