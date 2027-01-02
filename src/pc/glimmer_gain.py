#!/usr/bin/env python3
"""圧縮で小さくなった「信号の大きさ」を、倍率だけで元に戻す。容量も速さも変わらない。
1. 行ごとの縮み: 同じ入力を元の重みに通した出力 u と、圧縮した重みの出力 q をくらべ、a = <q-u, u> / <u, u> を行ごとに出し、その行に (1+a)^-強さ を掛ける。
2. 層の出力の縮み (post): 誤差が混ざったあとで大きさをそろえる (rms) ので、正しい成分はいつも少し小さくなる。元のモデルの同じ層の出力とくらべた傾き b を出し、層の出力の倍率に b^-強さ を掛ける。
TR_LIST=V141: 直すモデル (V160 のように、作り直した重みだけのフォルダでもよい)。TR_KS="ffn1att1,ffn1att1post1": 強さの組 (ffn/gate/up/down/att/post/from)。
結果は loop/gain-<名前>.json、行ごとの縮みは glimmer/v2/gain-<名前>.pt"""
from concurrent.futures import ThreadPoolExecutor
import re
from glimmer_core import *
from glimmer_attr import open_
from glimmer_eval import load


def main():
    begin()
    k_ = env("TR_LIST", "V141"); t0 = time.time(); T8, A = Gguf(Q8), open_(k_, Gguf(Q8)); z = np.load(DATA); keep = z["keep"]; tiny = int(env("V2_TEST", "0")) > 0
    KS = {}
    for s in env("TR_KS", "ffn1att1").split(","):  # 例: gate2up1down1att0post0.5
        d = {m[0]: float(m[1]) for m in re.findall(r"([a-z]+)([\d.]+)", s)}; f = d.get("ffn", 0.)
        KS[s] = {"ffn_gate": d.get("gate", f), "ffn_up": d.get("up", f), "ffn_down": d.get("down", f), **{x: d.get("att", 0.) for x in AT}, "from": d.get("from", 0.), "post": d.get("post", 0.)}
    first = next(iter(KS)); rng = np.random.default_rng(1)
    cal = Docs(z, "cal", pick=np.arange(2) if tiny else np.sort(rng.permutation(len(z["cal_n"]))[:int(env("TR_NCAL", "64"))]))
    val, ev = Docs(z, "val", pick=np.array([0, 9]) if tiny else None), Docs(z, "ev", pick=np.array([0, 20]) if tiny else None)
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep)); uni = np.unique(np.concatenate([d.ids.ravel() for d in (cal, val, ev)]))
    small = A.t["token_embd.weight"][0][1] == len(keep)
    eq = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni)
    X = {s: [cal.embed(eq), val.embed(eq), ev.embed(eq)] for s in KS}; del eq; XT = cal.embed(table([(T8, i) for i in uni], uni)); free()
    G, G8 = [norms(A, l) for l in range(LAYERS)], [norms(T8, l) for l in range(LAYERS)]; ex = ThreadPoolExecutor(1); AL, PO = {}, {s: {} for s in KS}
    read = lambda l: {x: T8.raw(f"blk.{l}.{x}.weight") for x in AT + FF}
    say(f"{k_} の縮みを戻します (強さ {', '.join(KS)}、手がかり {len(cal.n)}本)"); nxt = ex.submit(read, 0); us = [cal.use(k).cpu() for k in range(len(cal.b))]
    for l in range(LAYERS):
        raw = nxt.result(); nxt = ex.submit(read, min(l + 1, LAYERS - 1)); g, g8 = G[l], G8[l]; n_ = lambda x: f"blk.{l}.{x}.weight"
        for names, fn, pn in ((AT, att, "post_attention_norm"), (FF, ffn, "post_ffw_norm")):
            w = {x: load(A, n_(x)).to(BF) for x in names}; w8 = {x: decode(raw.pop(x), *T8.t[n_(x)][:2]).to(BF) for x in names}
            st = {x: [0., 0.] for x in names}

            def add(x, y, m):  # y: 入力、m: 使うところ
                y = y[m]
                for i in range(0, len(y), 8192):
                    u = lin(y[i:i + 8192], w8[x]); q = lin(y[i:i + 8192], w[x]); st[x][0] = st[x][0] + ((q - u) * u).sum(0); st[x][1] = st[x][1] + (u * u).sum(0)
            for k in range(len(XT)):
                x0, m = X[first][0][k].to(DEV).float(), us[k].to(DEV)
                if names is FF:
                    y = rms(x0) * g["ffn_norm"]; add("ffn_gate", y, m); add("ffn_up", y, m); add("ffn_down", mid(y, w), m)
                else:
                    y = rms(x0) * g["attn_norm"]
                    for x in AT[:4]:
                        add(x, y, m)
                    add("attn_output", heads(y, g, w), m)
            a = {x: st[x][0] / st[x][1].clamp_min(1e-20) for x in names}; AL.update({n_(x): v.cpu() for x, v in a.items()})
            R8 = []  # 元のモデルの、この層の出力
            for k in range(len(XT)):
                x0 = XT[k].to(DEV).float(); y = fn(x0, g8, w8); R8.append((y - x0)[us[k].to(DEV)].to(BF).cpu()); XT[k] = y.to(BF).to("cpu")
            del w8; free()
            for s, K in KS.items():
                on_ = l >= K["from"]; w1 = {x: w[x] * ((1 + a[x]).clamp(.5, 2) ** -(K[x] if on_ else 0.)).to(BF)[:, None] for x in names}
                num = den = 0.; S = X[s][0]
                R1 = []
                for k in range(len(S)):
                    x0 = S[k].to(DEV).float(); r = fn(x0, g, w1) - x0; u = R8[k].to(DEV).float(); q = r[us[k].to(DEV)]; num += float((q * u).sum()); den += float((u * u).sum()); R1.append(r.to(BF).cpu())
                b = num / max(den, 1e-20); c = b ** -(K["post"] if on_ else 0.); PO[s][f"{l}.{pn}"] = (b, c)
                for k in range(len(S)):
                    S[k] = (S[k].to(DEV).float() + c * R1[k].to(DEV).float()).to(BF).to("cpu")
                g1 = {**g, pn: g[pn] * c}
                for S in X[s][1:]:
                    for k in range(len(S)):
                        S[k] = fn(S[k].to(DEV).float(), g1, w1).to(BF).to("cpu")
                del w1, R1; free()
            del w, a, st, R8; free()
        if l % 13 == 12:
            print(f"  {l + 1}/{LAYERS}層 {time.time() - t0:.0f}秒 {vram()}  層の出力の傾き " + " ".join(f"{PO[s][f'{l}.post_attention_norm'][0]:.3f}/{PO[s][f'{l}.post_ffw_norm'][0]:.3f}" for s in KS), flush=True)
    save({"行": AL, "層": PO}, OUT / f"gain-{k_}.pt")
    T = torch.load(OUT / "teacher.pt"); O, on, new = head(T8, keep), T8.w("output_norm.weight"), A.w("output_norm.weight")
    P_ = ROOT / "loop" / f"gain-{k_}.json"; J = json.loads(P_.read_text(encoding="utf-8")) if P_.exists() else {}
    for s in KS:
        for t in (1., 1.04, .96) if s == first or KS[s]["post"] else (1.,):  # 最後の倍率 (答えのくっきりさ) も変えてみる
            rv, re_ = score(val, X[s][1], T["val"], on, O, new * t, pos), score(ev, X[s][2], T["ev"], on, O, new * t, pos); nm = s + (f"最後{t}" if t != 1 else "")
            J[nm] = {"選ぶ用": rv.tolist(), "文章ごと": re_.tolist(), "日本語か": ev.ja.tolist()}; say(f"{k_} {nm}: 選ぶ用 {rv[:, 0].mean():.4f}  {show(re_, ev.ja)}")
    J["層の出力の傾き"] = PO; put(P_, json.dumps(J, ensure_ascii=False))
    by = {}
    for n, v in AL.items():
        by.setdefault(n.split(".")[2], []).append(float(v.mean()))
    say("  行の縮みの平均: " + "  ".join(f"{x} {np.mean(v):+.3f}" for x, v in by.items()))
    for s in KS:
        say(f"  {s} 層の出力の傾き: 注意 " + " ".join(f"{PO[s][f'{l}.post_attention_norm'][0]:.2f}" for l in range(0, LAYERS, 4)) + "  FFN " + " ".join(f"{PO[s][f'{l}.post_ffw_norm'][0]:.2f}" for l in range(0, LAYERS, 4)))
    say(f"  ({(time.time() - t0) / 60:.0f}分)")


if __name__ == "__main__":
    main()
