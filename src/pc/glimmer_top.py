#!/usr/bin/env python3
"""「清書」の案の検討: GPU は今までどおり全部の部品をあらく計算し、そのあいだに CPU が、単語ごとに大きく動いた k個の部品だけを 4bit で正確に計算し直して、差しかえる。
どれだけ元のモデルに近づくかを測る。部品を選ぶのは GPU のあらい計算の結果 (大きさ × 出口の行の長さ) なので、CPU が探す手間はいらない。
TR_BASE=V170: 今の重み。TR_VARS: 最後まで通して測るもの。「1000」= 上から1000個、「1000m50」= RAM に置く部品をよく選ばれる50%だけにする、「1000d」= 出口の行だけ直す、「1000a」= 答えの部分だけ直す。
「250f1000」= いつも同じ 1000個 (誤差の平均が大きい部品) + 単語ごとに残りから250個、「0f1300」= いつも同じ 1300個だけ (選ぶ手間がなく、CPU は FFN の入力が出たときから計算を始められる)。
うしろに付けるもの: p = 大きさでなく、予想した誤差の大きさで選ぶ。e = GPU の分は消さず、入口 (gate と up) のずれの分だけを足す。l = e と同じで、足すのは次の層の注意が終わったあと (CPU が使える時間が2倍以上になる。次の層の注意だけは、直す前の値を見る)。x = e や l で、出口 (down) のずれの分も足す。
層ごとの誤差は、TR_BASE の流れの上で、いろいろな k と選び方について測る (TR_LOCAL=0 で省く)。結果は loop/top-result.json"""
import re
from concurrent.futures import ThreadPoolExecutor
from glimmer_core import *
from glimmer_attr import open_
from glimmer_eval import load
import glimmer_lab as lab, glimmer_remake as rmk
from glimmer_ora import hadamard

BASE, VARS, LOCAL, L0 = env("TR_BASE", "V170"), [x for x in env("TR_VARS", "1000,1000m50").split(",") if x], env("TR_LOCAL", "1") == "1", int(env("TR_L0", "11"))
RES, KS, BB = ROOT / "loop" / "top-result.json", (250, 500, 1000, 2000, 4000), 1024
BITS = int(env("TR_BITS", "4"))  # CPU が読む行の bit
DUMP = [int(x) for x in env("TR_DUMP", "").split(",") if x]  # この層の元の重み (Q8_0) と入力の見本を loop/dump/ に書き出す (作業場で、形式の検討に使う)


def near(x, b=BITS):
    """行ごとに b bit に丸める。倍率は、誤差がいちばん小さいもの"""
    o = torch.empty_like(x, dtype=BF); hi = 2 ** (b - 1)
    for i in range(0, len(x), 2048):
        v = x[i:i + 2048].float(); mx, vv, best = v.abs().amax(1).clamp_min(1e-12), (v * v).sum(1), None
        for k in range(12):
            q = (v / (mx * (.3 + .75 * k / 11) / (hi - 1))[:, None]).round().clamp(-hi, hi - 1); a, c = (q * v).sum(1), (q * q).sum(1) + 1e-12; e = vv - a * a / c; r = q * (a / c)[:, None]
            best = (e, r) if best is None else (torch.minimum(e, best[0]), torch.where((e < best[0])[:, None], r, best[1]))
        o[i:i + 2048] = best[1].to(BF)
    return o


def rows4(w8, y2, pn):
    """CPU が読む行。gate と up は、GPU と同じ回転をかけた入力で使う (128個ごとの倍率つき)。down は、出口ごとの倍率つき。返り値は、ふつうの重みの形に戻したもの"""
    SG, had = rmk.SG[E], lab.had; o = {}; ys = y2.view(-1, 128).mean(1).clamp_min(1e-20).sqrt()
    for x in ("ffn_gate", "ffn_up"):
        r = had(w8[x].float() * SG, 1); s = ((r ** 2).mean(0).view(-1, 128).mean(1).sqrt() / ys).sqrt().repeat_interleave(128); o[x] = (had(near(r / s).float() * s, 1) * SG).to(BF); del r
    d = w8["ffn_down"].float(); s = ((d ** 2).mean(1).sqrt() / pn.abs().clamp_min(1e-6)).sqrt(); o["ffn_down"] = (near((d / s[:, None]).T.contiguous()).float() * s).T.contiguous().to(BF); return o


def var(s):
    if re.fullmatch(r"[ACF]+", s):  # A = 注意を、C = CPU の層 (TR_L0 より前) の FFN を、F = GPU の層の FFN を、元の重みにする (どこがずれの元かを調べる)
        return dict(k=0, f=0, m=1, down=False, ans=False, p=False, e=False, late=False, full=False, x=s)
    m = re.fullmatch(r"(\d+)(?:f(\d+))?(?:m(\d+))?([dapelx]*)", s)
    return dict(k=int(m[1]), f=int(m[2] or 0), m=int(m[3] or 100) / 100, down="d" in m[4], ans="a" in m[4], p="p" in m[4], e="e" in m[4] or "l" in m[4], late="l" in m[4], full="x" in m[4], x="")


def kth(e, k):
    return e.topk(k, dim=-1)[0][..., -1:]


def guess(a, u, h, dwn, st):  # 部品ごとの、出力の誤差の予想 (gate・up・down の誤差の大きさの平均から)
    s = torch.sigmoid(a); return dwn * (((s + a * s * (1 - s)) * u) ** 2 * st["va"] + F.silu(a) ** 2 * st["vu"] + h ** 2 * st["vd"]).sqrt()


def fixed(y, w, w4, dwn, v, ok, fx=None, st=None):  # 清書つきの FFN の出力と、あとから足す分。ok: RAM に置く部品、fx: いつも計算する部品
    a, u = lin(y, w["ffn_gate"]), lin(y, w["ffn_up"]); h = F.silu(a) * u; e = (guess(a, u, h, dwn, st) if v["p"] else (h * dwn).abs()) * ok
    if v["e"]:
        m = e >= kth(e, v["k"]).clamp_min(1e-20); h4 = mid(y, w4); c = lin(h4 * m, w4["ffn_down"]) - lin(h * m, w["ffn_down"]) if v["full"] else lin((h4 - h) * m, w4["ffn_down"]); o = lin(h, w["ffn_down"]) if fx is None else lin(h * ~fx, w["ffn_down"]) + lin(h4 * fx, w4["ffn_down"]); return o, c
    m = e >= kth(e, v["k"]).clamp_min(1e-20) if v["k"] else torch.zeros_like(e, dtype=torch.bool); m = m if fx is None else m | fx; h4 = h if v["down"] else mid(y, w4)
    return lin(h * ~m, w["ffn_down"]) + lin(h4 * m, w4["ffn_down"]), None


def cost(Y, w, w8, pn):
    """部品ごとの、出力の誤差の平均 (元のモデルの出力の大きさに対する割合) と、gate・up・down の誤差の大きさの平均"""
    D, D8 = w["ffn_down"], w8["ffn_down"]; d1, dwn = ((x.float() * pn[:, None]).norm(dim=0) for x in (D, D8)); dot = (D.float() * D8.float() * pn[:, None] ** 2).sum(0); e = n = va = vu = 0.
    for y in Y():
        a, u, a8, u8 = lin(y, w["ffn_gate"]), lin(y, w["ffn_up"]), lin(y, w8["ffn_gate"]), lin(y, w8["ffn_up"]); va = va + ((a - a8) ** 2).sum(0); vu = vu + ((u - u8) ** 2).sum(0); h, h8 = F.silu(a) * u, F.silu(a8) * u8; e = e + (((h * d1) ** 2 - 2 * h * h8 * dot + (h8 * dwn) ** 2) / (lin(h8, D8) ** 2).mean(-1, keepdim=True)).sum(0); n += len(y)
    return dict(e=e / n, va=va / n, vu=vu / n, vd=((d1 ** 2 - 2 * dot + dwn ** 2) / dwn ** 2).clamp_min(0))


def local(l, Y, w, w8, w4, pn):
    """この層の出力の誤差 (元のモデルの計算に対する割合、%)"""
    D, D8, D4 = (x["ffn_down"] for x in (w, w8, w4)); nrm = lambda d: (d.float() * pn[:, None]).norm(dim=0); dwn, d1 = nrm(D8), nrm(D); dot = (D.float() * D8.float() * pn[:, None] ** 2).sum(0)
    out = lambda o: rms(o, 1e-8) * pn; J = {}; add = lambda k, v: J.__setitem__(k, J.get(k, 0.) + float(v)); cnt = torch.zeros((len(KS), NF), device=DEV); va = vu = ej = 0.
    for y in Y():  # 選び方 s のための、入口の2枚の誤差の大きさ (部品ごと) と、部品ごとの誤差の平均
        a, u, a8, u8 = lin(y, w["ffn_gate"]), lin(y, w["ffn_up"]), lin(y, w8["ffn_gate"]), lin(y, w8["ffn_up"]); va = va + ((a - a8) ** 2).sum(0); vu = vu + ((u - u8) ** 2).sum(0); add("n", len(y)); h, h8 = F.silu(a) * u, F.silu(a8) * u8
        ej = ej + (((h * d1) ** 2 - 2 * h * h8 * dot + (h8 * dwn) ** 2) / (lin(h8, D8) ** 2).mean(-1, keepdim=True)).sum(0)
    del a, u, a8, u8, h, h8; fs = ej.argsort(descending=True); FX = {f: torch.zeros(NF, device=DEV).index_fill_(0, fs[:f], 1.) for f in (500, 1000, 2000)}
    va, vu = va / J["n"], vu / J["n"]; vd = ((d1 ** 2 - 2 * dot + dwn ** 2) / dwn ** 2).clamp_min(0)
    for y in Y():
        a, u = lin(y, w["ffn_gate"]), lin(y, w["ffn_up"]); s_ = torch.sigmoid(a); h = F.silu(a) * u; h8, h4 = mid(y, w8), mid(y, w4); r = out(lin(h8, D8)); add("全", (r ** 2).sum()); er = lambda o: ((out(o) - r) ** 2).sum()
        add("今", er(lin(h, D))); add("入口だけ正確", er(lin(h8, D))); add("出口だけ正確", er(lin(h, D8))); add("全部4bit", er(lin(h4, D4)))
        sc = {"": (h * dwn).abs(), "理想": ((h * d1) ** 2 - 2 * h * h8 * dot + (h8 * dwn) ** 2).clamp_min(0).sqrt(), "予想": dwn * (((s_ + a * s_ * (1 - s_)) * u) ** 2 * va + F.silu(a) ** 2 * vu + h ** 2 * vd).sqrt()}; en = ((h8 * dwn) ** 2).sum(-1)
        for i, k in enumerate(KS):
            for t, e in sc.items():
                m = e >= kth(e, k); p = lin(h * ~m, D); add(f"{k}{t}", er(p + lin(h4 * m, D4)))
                if not t:
                    add(f"{k}出口だけ", er(p + lin(h * m, D4))); add(f"{k}大きさ", (((h8 * dwn) ** 2 * m).sum(-1) / en).sum()); cnt[i] += (m * (e - kth(e, k) * .9) ** 2).sum(0)
        e = sc[""]
        for f, fx in FX.items():  # いつも同じ f 個 + 単語ごとに、残りから k個
            for k in (0, 250, 500, 1000):
                m = fx > 0 if k == 0 else (e * (1 - fx) >= kth(e * (1 - fx), k)) | (fx > 0); add(f"いつも{f}+{k}", er(lin(h * ~m, D) + lin(h4 * m, D4)))
        del a, u, s_, h, h8, h4, sc, m, e, p
    n, tot = J.pop("n"), J.pop("全"); o = {k: round(100 * (v / n if k.endswith("大きさ") else v / tot), 2) for k, v in J.items()}
    c = cnt.sort(1, descending=True)[0].cumsum(1); c = c / c[:, -1:]; o["よく選ばれる部品25・50・75%が占める割合"] = {k: [round(100 * float(c[i, int(NF * f) - 1]), 1) for f in (.25, .5, .75)] for i, k in enumerate(KS)}
    say(f"  {l}層 今 {o['今']}% (入口だけ正確 {o['入口だけ正確']}、出口だけ正確 {o['出口だけ正確']}、全部4bit {o['全部4bit']})  " + "  ".join(f"{k}個: {o[str(k)]}% 理想{o[f'{k}理想']} 予想{o[f'{k}予想']} 出口だけ{o[f'{k}出口だけ']} (大きさの{o[f'{k}大きさ']:.0f}%、半分の部品で{o['よく選ばれる部品25・50・75%が占める割合'][k][1]:.0f}%)" for k in KS) + "  いつも同じ部品＋単語ごと: " + " ".join(f"{k[3:]}:{v}%" for k, v in o.items() if k.startswith("いつも"))); return o


def main():
    begin(); lab.HAD = hadamard(DEV); rmk.signs(); z = np.load(DATA); keep, tiny = z["keep"], int(env("V2_TEST", "0")) > 0; ev, val = Docs(z, "ev", pick=np.array([0, 1, 20, 21]) if tiny else None), Docs(z, "val", pick=np.array([0, 9]) if tiny else None); T8, A = Gguf(Q8), open_(BASE, Gguf(Q8))
    J = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}; pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep)); uni = np.unique(np.concatenate([ev.ids.ravel(), val.ids.ravel()])); small = A.t["token_embd.weight"][0][1] == len(keep)
    tab = table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni); VS = {s: var(s) for s in VARS}; XS = {s: [d.embed(tab) for d in (val, ev)] for s in VARS}; X0 = val.embed(tab) if LOCAL else None; del tab; free()
    nm, t0 = (lambda l, x: f"blk.{l}.{x}.weight"), time.time(); ex = ThreadPoolExecutor(1); ab = "".join(v["x"] for v in VS.values()); read = lambda l: {x: T8.raw(nm(l, x)) for x in (AT if "A" in ab else ()) + (FF if l >= L0 or "C" in ab else ())}; nxt = ex.submit(read, 0); LO, LATE = {}, {}
    say(f"{BASE} に「清書」を足したときの見積もり (通して測るもの: {' '.join(VARS)}、CPU の行は {BITS}bit)")
    for l in range(LAYERS):
        g, w = norms(A, l), {x: load(A, nm(l, x)) for x in AT}; raw = nxt.result(); nxt = ex.submit(read, l + 1) if l + 1 < LAYERS else None; run = lambda f: [[f(x.to(DEV).float(), D, k).to(BF).to("cpu") for k, x in enumerate(X)] for D, X in zip((val, ev), XC)]
        f_ = lambda x, D, k: att(x, g, w); wa = {x: decode(raw.pop(x), *T8.t[nm(l, x)][:2]).to(BF) for x in AT} if "A" in ab else w
        for s in VARS:
            XC = XS[s]; wx = wa if "A" in VS[s]["x"] else w; XS[s] = run(lambda x, D, k: att(x, g, wx) + (LATE.pop((s, D is ev, k)).to(DEV).float() if (s, D is ev, k) in LATE else 0))
        if LOCAL:
            X0 = [f_(x.to(DEV).float(), 0, 0).to(BF).to("cpu") for x in X0]
        wa = wx = None; w = {x: load(A, nm(l, x)).to(BF) for x in FF}; free()
        if l < L0:  # CPU だけで計算する層
            f_ = lambda x, D, k: ffn(x, g, w); w8 = {x: decode(raw.pop(x), *T8.t[nm(l, x)][:2]).to(BF) for x in FF} if raw else w
            for s in VARS:
                XC = XS[s]; XS[s] = run(f_ if "C" not in VS[s]["x"] else lambda x, D, k: ffn(x, g, w8))
            del w8
        else:
            raw8 = dict(raw) if l in DUMP else None; w8 = {x: decode(raw.pop(x), *T8.t[nm(l, x)][:2]).to(BF) for x in FF}; pn = g["post_ffw_norm"]; dwn = (w8["ffn_down"].float() * pn[:, None]).norm(dim=0); yf = lambda x: rms(x) * g["ffn_norm"]; y2 = n2 = 0
            for k, x in enumerate(X0 if LOCAL else XS[VARS[0]][0]):  # 回転した入力の、列ごとの大きさ
                y = lab.had(yf(x.to(DEV).float())[val.use(k, 0)] * rmk.SG[E], 1); y2 = y2 + (y ** 2).sum(0); n2 += len(y)
            w4 = rows4(w8, y2 / n2, pn)
            if LOCAL:
                def Y():
                    for k, x in enumerate(X0):
                        yield from yf(x.to(DEV).float())[val.ans(k) & val.use(k, 0)].split(BB)
                if l in DUMP:
                    d = ROOT / "loop" / "dump"; d.mkdir(exist_ok=True); y = torch.cat(list(Y()))[:6144]; save({"y": y.to(BF).cpu(), "pn": pn.cpu(), "fn": g["ffn_norm"].cpu()}, d / f"y-{l}.pt")
                    for x in FF:
                        (d / f"q8-{l}-{x}.bin").write_bytes(raw8[x].tobytes())
                LO[l] = local(l, Y, w, w8, w4, pn); put(ROOT / "loop" / f"top-{BASE}.json", json.dumps(LO, ensure_ascii=False, indent=1))
            if LOCAL:
                X0 = [ffn(x.to(DEV).float(), g, w).to(BF).to("cpu") for x in X0]
            for s, v in VS.items():
                if v["x"]:
                    XC = XS[s]; XS[s] = run(lambda x, D, k: ffn(x, g, w8 if "F" in v["x"] else w)); continue
                ok = torch.ones(NF, device=DEV); XC = XS[s]; fx = st = None
                if v["f"] or v["p"]:
                    st = cost(lambda: (y for k, x in enumerate(XC[0]) for y in yf(x.to(DEV).float())[val.use(k, 0)].split(BB)), w, w8, pn)
                if v["f"]:
                    fx = torch.zeros(NF, dtype=torch.bool, device=DEV); fx[st["e"].argsort(descending=True)[:v["f"]]] = True; ok = 1 - fx.float()
                if v["m"] < 1:  # RAM に置く部品を、選ぶ用の文章で決める
                    c = torch.zeros(NF, device=DEV)
                    for k, x in enumerate(XC[0]):
                        for y in yf(x.to(DEV).float())[val.use(k, 0)].split(BB):
                            e = (mid(y, w) * dwn).abs(); c += (e * (e >= kth(e, v["k"]))).pow(2).sum(0)
                    ok = (c >= kth(c, int(NF * v["m"]))).float()

                def f_(x, D, k):
                    o, c = zip(*[fixed(y, w, w4, dwn, v, ok, fx, st) for i in range(len(x)) for y in yf(x[i]).split(BB)]); o = torch.cat(o).view(x.shape)
                    if v["e"]:
                        c = torch.cat(c).view(x.shape); g_ = rms(o, 1e-8) * pn; d = rms(o + c, 1e-8) * pn
                        if v["late"] and l < LAYERS - 1:  # 次の層の注意のあとで足す
                            LATE[s, D is ev, k] = (d - g_).to(BF).to("cpu"); return x + g_
                        return x + d
                    if v["ans"]:
                        o = torch.where(D.ans(k)[..., None], o, lin(mid(yf(x), w), w["ffn_down"]))
                    return x + rms(o, 1e-8) * pn
                XS[s] = run(f_)
            del w4, w8
        del w; free()
        if l % 10 == 9:
            print(f"  {l + 1}/{LAYERS}層 {time.time() - t0:.0f}秒 {vram()}", flush=True)
    T = torch.load(OUT / "teacher.pt") if not tiny else {"val": XS[VARS[0]][0], "ev": XS[VARS[0]][1]}; O, on, new = head(T8, keep), T8.w("output_norm.weight"), A.w("output_norm.weight")
    for s in VARS:
        a, b = (score(D, X, T[q], on, O, new, pos) for D, X, q in zip((val, ev), XS[s], ("val", "ev"))); J[f"{BASE}|{s}|{BITS}bit"] = {"選ぶ用": a.tolist(), "文章ごと": b.tolist(), "日本語か": ev.ja.tolist()}; say(f"{BASE} ＋ 清書 {s:<8} 選ぶ用のずれ {a[:, 0].mean():.4f}  採点用 {show(b, ev.ja)}")
    put(RES, json.dumps(J, ensure_ascii=False)); say(f"おわり ({(time.time() - t0) / 60:.0f}分)")


if __name__ == "__main__":
    main()
