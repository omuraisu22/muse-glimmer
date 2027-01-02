#!/usr/bin/env python3
"""本物の llama.cpp (GPU と CPU の自作の計算) の答えが、この道具 (PyTorch) の計算と合っているか、元のモデルからどれだけずれているかを確かめる。
文章は、Glimmer 自身が書いた答え 16本 (loop/kld-text.bin、答え 5,018語)。本物のほうは glimmer_bench.py の TR_STAGE=real で、1語ずつ読ませて上位64個の確率を記録しておく (loop/kld-<名前>.bin)。
TR_LIST=V170,V141+e7: PyTorch で計算するモデル (元のモデル Q8 は、はじめに1回だけ)。うしろに ~FQ2 を付けると、「清書」つき (muse-fine-FQ2.bin。しきい値の倍率は TR_GAIN)。TR_REAL=V170,V141: くらべる記録。結果は loop/same-result.json。
TR_TEXT=kld-short.bin: 使う文章のファイル。PyTorch の計算のほうも、同じ形 (上位64個の番号と確率) で loop/same-<モデル>-<文章>.bin に書く"""
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_attr import open_
from glimmer_eval import load

RES, TEXT = ROOT / "loop" / "same-result.json", env("TR_TEXT", "kld-text.bin")
if Path(TEXT).name != TEXT or not TEXT.startswith("kld-"):
    raise ValueError("使えない名前")
TN = "" if TEXT == "kld-text.bin" else "-" + Path(TEXT).stem[4:]


def text(keep):  # [本数] ([語数][答えの始まり] 番号…)。番号は、単語をへらしたあとの番号
    a, p, o = np.fromfile(ROOT / "loop" / TEXT, np.int32), 1, []
    for _ in range(a[0]):
        n, s = int(a[p]), int(a[p + 1]); o.append((keep[a[p + 2:p + 2 + n]], s, n)); p += 2 + n
    L = max(n for *_, n in o); ids = np.zeros((len(o), L), np.int32)
    for i, (t, _, n) in enumerate(o):
        ids[i, :n] = t
    return {"k_ids": ids, "k_p": np.array([s for _, s, _ in o]), "k_n": np.array([n for *_, n in o]), "k_ja": np.zeros(len(o), bool)}


def main():
    begin(); keep = np.load(DATA)["keep"]; D, T8 = Docs(text(keep), "k"), Gguf(Q8); ex = ThreadPoolExecutor(1); J = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep)); uni = np.unique(D.ids); nm = lambda l, x: f"blk.{l}.{x}.weight"
    at = {int(i): (k, j) for k, (I, _) in enumerate(D.b) for j, i in enumerate(I)}; real = {x: np.fromfile(ROOT / "loop" / f"kld-{x}.bin", np.float32).reshape(-1, 64, 2) for x in env("TR_REAL", "").split(",") if x}
    N = int((D.n - 1 - D.p).sum()); assert all(len(v) == N for v in real.values()), (N, [len(v) for v in real.values()])
    for name in [x for x in env("TR_LIST", "Q8").split(",") if x]:
        todo = [x for x in real if f"{name}{TN}|{x}" not in J]; fo = ROOT / "loop" / f"same-{name}{TN}.bin"
        if not todo and fo.exists():
            continue
        f = OUT / f"same-{name}{TN}.pt"  # 最後の層を出たところの値 (元のモデルのぶんは、次から使い回す)
        if name == "Q8" and f.exists():
            X, on = torch.load(f); on = on.to(DEV)
        else:
            t0 = time.time(); k_, _, fine = name.partition("~"); k_, _, sparse = k_.partition("+"); late, FL = {}, None
            if fine:
                from glimmer_fine import Load, ffn2, NOW
                FL = Load(fine); gain, cn = float(env("TR_GAIN", "1")), [0., 0]
            A = T8 if name == "Q8" else open_(k_, T8); small = A.t["token_embd.weight"][0][1] == len(keep)
            X = D.embed(table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni)); S = Sparse(SPARSE, OUT / f"est-{sparse}.pt" if sparse != "20" else None) if sparse else None
            import glimmer_side as sd; LT = sd.Late(A)
            g_ = [norms(A, l) for l in range(LAYERS)]; read = lambda l: {x: T8.raw(nm(l, x)) for x in AT + FF}; nxt = ex.submit(read, 0) if name == "Q8" else None
            for l in range(LAYERS):
                raw = nxt.result() if nxt else None; nxt = ex.submit(read, l + 1) if raw and l + 1 < LAYERS else None
                for names in (AT, FF):
                    w = {x: decode(raw.pop(x), *T8.t[nm(l, x)][:2]).to(BF) if raw else load(A, nm(l, x)) for x in names}; zs = S.load(l) if S and names is FF and l in S.l else None
                    fi = FL.load(l) if FL and names is FF and l in FL.t else None; lw = LT.load(l) if names is FF else None
                    for i in range(len(X)):
                        x = X[i].to(DEV).float()
                        if fi:  # 清書: 足りない分は、次の層の注意のあとで足す
                            x, c_, n_ = ffn2(fi, x, g_[l], w, gain); cn[0] += n_; cn[1] += x.shape[0] * x.shape[1]; X[i] = (x + c_ if l == LAYERS - 1 or NOW else x).to(BF).to("cpu"); late.update({} if NOW else {i: c_.to(BF).to("cpu")}); continue
                        if lw:  # あと足し
                            c_ = sd.Late.of(lw, x, g_[l]); x = ffn(x, g_[l], w); X[i] = (x + c_ if l >= sd.NOW else x).to(BF).to("cpu"); late.update({} if l >= sd.NOW else {i: c_.to(BF).to("cpu")}); continue
                        X[i] = (att(x, g_[l], w) + (late.pop(i).to(DEV).float() if i in late else 0) if names is AT else ffn(x, g_[l], w, zs, D.ans(i) if zs is not None else None)).to(BF).to("cpu")
                    del fi
                    del w, zs; free()
                if l % 13 == 12:
                    print(f"  {name} {l + 1}/{LAYERS}層 {time.time() - t0:.0f}秒", flush=True)
            on = A.w("output_norm.weight")
            if FL:
                say(f"  {name}: 1語あたり {cn[0] / cn[1]:.0f}個")
            if name == "Q8":
                save((X, on.cpu()), f)
        O, c, r, out = head(T8, keep), 0, {x: [] for x in todo}, []
        for d in range(len(D.n)):
            k, j = at[d]; a, n = int(D.p[d]), int(D.n[d])
            for s in range(a, n - 1, 256):
                e = min(n - 1, s + 256); q = logp(lin(rms(X[k][j, s:e].to(DEV)) * on, O)); z = q.topk(64, 1); out.append(torch.stack((z[1].float(), z[0].exp()), 2).cpu().numpy().astype(np.float32))
                for x in todo:
                    v = torch.from_numpy(real[x][c:c + e - s].copy()).to(DEV); i, pr = v[..., 0].long(), v[..., 1].clamp_min(1e-9); lp = q.gather(1, i); p = lp.exp()
                    ra, rb = (1 - p.sum(1)).clamp_min(1e-7), (1 - pr.sum(1)).clamp_min(1e-7)
                    r[x] += torch.stack(((p * (lp - pr.log())).sum(1) + ra * (ra / rb).log(), (q.argmax(1) == i[:, 0]).float()), 1).tolist()
                c += e - s
        del O; free(); np.concatenate(out).tofile(fo)
        for x in todo:
            v = np.array(r[x]); J[f"{name}{TN}|{x}"] = dict(ずれ=float(v[:, 0].mean()), 中央=float(np.median(v[:, 0])), 一致=float(100 * v[:, 1].mean())); say(f"{name:<9} と 本物の {x:<12} ずれ {v[:, 0].mean():.4f} (中央 {np.median(v[:, 0]):.4f})、1位が同じ {100 * v[:, 1].mean():.2f}%  {len(v)}語")
        put(RES, json.dumps(J, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
