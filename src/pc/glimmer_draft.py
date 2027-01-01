#!/usr/bin/env python3
"""自作の下書き係 (EAGLE-3 の形、V141 専用) を1から作る。TR_STAGE で選ぶ。
collect: 本体 (TR_BASE、例 V141+e7) に文章を読ませて、3つの層の途中の値と、次の単語の予想 (上位16個) をためる。
         途中の値は、層ごとに 6656個 → 1024個に縮めてためる (下書き係の入口の計算に、あとで掛け合わせて戻せる)
train:   ためた値で下書き係を学習し、確かめ用の文章で当たる割合と、速さの見込みを出す
export:  学習した下書き係を、llama.cpp で動く形 (loop/draft-名前.gguf) に書き出す
speed:   本物の llama-server で、下書き係ありの速さを測る
下書き係の約束 (llama.cpp の draft-eagle3): 位置 P には「単語 P+1 と、本体の位置 P の途中の値」を入れて、単語 P+2 を予想する。
2語目からは、本体の値の代わりに、自分の1つ前の値を使う。"""
from glimmer_core import *
from glimmer_eval import find, load

BASE, NAME = env("TR_BASE", "V141+e7"), env("TR_NAME", "d1")
TAPS = [int(x) for x in env("TR_TAPS", "2,26,51").split(",")]  # 途中の値を取る層 (その層の入口)
TRAIN = Path(env("TR_TRAIN", str(ROOT / "loop" / "glimmer-train2.npz")))
PK, TOP, CHUNK = 1024, 16, int(env("TR_CHUNK", "300"))
DD = OUT / ("draft-" + NAME)
RES = ROOT / "loop" / "draft-result.json"


# ---- 値をためる
def collect():
    base, _, est = BASE.partition("+")
    A, T8 = Gguf(find(base)), Gguf(Q8)
    z, zt = np.load(DATA), np.load(TRAIN)
    keep = z["keep"]
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep))
    small = A.t["token_embd.weight"][0][1] == len(keep)
    tiny = int(env("V2_TEST", "0")) > 0
    more = env("TR_EXTRA", "")  # loop の中の npz。確かめ用の文章を1組足す (名前は npz の中の頭の部分)
    n = len(zt["tr_n"])
    parts = [(f"tr{i // CHUNK}", zt, "tr", np.arange(i, min(i + CHUNK, n))) for i in range(0, n, CHUNK)] + [("val", z, "val", None), ("ev", z, "ev", None)]  # はじめの組で、縮め方を決める
    if more:
        parts = []
        for f_ in more.split(","):
            ze = np.load(ROOT / "loop" / f_); k_ = ze.files[0].split("_")[0]
            parts.append((k_, ze, k_, None))
    if tiny:
        parts = [("tr0", zt, "tr", np.arange(12)), ("val", z, "val", np.array([0, 9])), ("ev", z, "ev", np.array([0, 20]))]
    sp = Sparse(SPARSE, OUT / f"est-{est}.pt") if est else None
    bf = DD / "basis.pt"
    if env("TR_BASIS", "") and not bf.exists():  # 縮め方は、前に作った組のものを使う (値を混ぜて学習できる)
        import shutil
        shutil.copyfile(OUT / f"draft-{env('TR_BASIS', '')}" / "basis.pt", bf)
    B = torch.load(bf) if bf.exists() else {}
    say(f"下書き係のデータをためます ({BASE}、{TAPS} 層の入口、{len(parts)}組)")
    for name, src, key, pick in parts:
        f = DD / f"{name}.npz"
        if f.exists():
            continue
        t0, D = time.time(), Docs(src, key, 4, pick)
        uni = np.unique(D.ids)
        X = D.embed(table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni))
        off = np.concatenate([[0], np.cumsum(D.n)]).astype(np.int64)  # 文章ごとの置き場所
        Fe = np.zeros((off[-1], len(TAPS), PK), np.float16)

        def tap(j):
            if j not in B:  # 縮め方: 列ごとの大きさをそろえてから、よく動く向きを上から1024個
                S = torch.zeros((E, E), device=DEV); c = 0
                for k in range(len(X)):
                    y = X[k].to(DEV).float()[D.use(k)]; S.addmm_(y.T, y); c += len(y)
                s = (S.diagonal() / c).sqrt().clamp_min(1e-6)
                ev, V = torch.linalg.eigh(S / c / s / s[:, None])
                B[j] = (V[:, -PK:].flip(1) / s[:, None]).float().cpu()  # E x 1024
                say(f"  {TAPS[j]}層の入口: 1024個で元の動きの {100 * float(ev[-PK:].sum() / ev.sum()):.1f}%")
                del S, V; free()
            b = B[j].to(DEV)
            for k, (idx, L) in enumerate(D.b):
                y = (X[k].to(DEV).float() @ b).to(torch.float16).cpu().numpy()
                for r, i in enumerate(idx):
                    Fe[off[i]:off[i + 1], j] = y[r, :D.n[i]]
        for l in range(LAYERS):
            if l in TAPS:
                tap(TAPS.index(l))
            g = norms(A, l)
            for names in (AT, FF):
                w = {x: load(A, f"blk.{l}.{x}.weight") for x in names}
                s = sp.load(l) if sp and names is FF and l in sp.l else None
                for k in range(len(X)):
                    x = X[k].to(DEV).float()
                    X[k] = (att(x, g, w) if names is AT else ffn(x, g, w, s, D.ans(k) if s is not None else None)).to(BF).to("cpu")
                del w, s; free()
            if l % 13 == 12:
                print(f"  {name} {l + 1}/{LAYERS}層 {time.time() - t0:.0f}秒", flush=True)
        if not bf.exists():
            save(B, bf)
        O, on = head(T8, keep), A.w("output_norm.weight")
        ti, tp = np.zeros((off[-1], TOP), np.int32), np.zeros((off[-1], TOP), np.float16)  # keep の中の番号、確率
        for k, (idx, L) in enumerate(D.b):
            for r, i in enumerate(idx):
                a, m = max(0, int(D.p[i]) - 1), int(D.n[i])
                for q in range(a, m, 256):
                    e = min(m, q + 256)
                    v, t = logp(lin(rms(X[k][r, q:e].to(DEV)) * on, O)).exp().topk(TOP, -1)
                    ti[off[i] + q:off[i] + e], tp[off[i] + q:off[i] + e] = t.cpu().numpy(), v.float().cpu().numpy()
        del O, X; free()
        ids = np.concatenate([D.ids[i, :D.n[i]] for i in range(len(D.n))]).astype(np.int32)
        with open(str(f) + ".part", "wb") as o:
            np.savez(o, f=Fe, ids=np.maximum(pos[ids], 0).astype(np.int32), off=off, p=D.p, ja=D.ja, ti=ti, tp=tp)
        os.replace(str(f) + ".part", f)
        say(f"  {name}: 文章 {len(D.n)}本、{off[-1]}語 ({time.time() - t0:.0f}秒、{vram()})")


def lens():
    """途中の層の値だけから、最後の単語がどれくらいわかるかを調べる。単語選びを先に始めてよいか、次の単語を早めに当てられるかを見る"""
    base, _, est = BASE.partition("+")
    A, T8 = Gguf(find(base)), Gguf(Q8)
    z = np.load(DATA); keep = z["keep"]
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep))
    small = A.t["token_embd.weight"][0][1] == len(keep)
    sp = Sparse(SPARSE, OUT / f"est-{est}.pt") if est else None
    LS = [int(x) for x in env("TR_LENS", "24,28,32,36,38,40,42,44,46,48,49,50,51").split(",")]
    KS = (256, 512, 1024, 2048, 4096, 8192)
    O, on = head(T8, keep), A.w("output_norm.weight")
    RESL = {}
    for f_ in env("TR_EXTRA", "glimmer-own36.npz").split(","):
        ze = np.load(ROOT / "loop" / f_); k_ = ze.files[0].split("_")[0]
        D = Docs(ze, k_, 4, None)
        uni = np.unique(D.ids)
        X = D.embed(table([((A, pos[i]) if pos[i] >= 0 else (T8, i)) if small else (A, i) for i in uni], uni))
        keepx = {}
        for l in range(LAYERS):
            if l in LS:
                keepx[l] = [x.clone() for x in X]
            g = norms(A, l)
            for names in (AT, FF):
                w = {x: load(A, f"blk.{l}.{x}.weight") for x in names}
                s = sp.load(l) if sp and names is FF and l in sp.l else None
                for k in range(len(X)):
                    x = X[k].to(DEV).float()
                    X[k] = (att(x, g, w) if names is AT else ffn(x, g, w, s, D.ans(k) if s is not None else None)).to(BF).to("cpu")
                del w, s; free()
        acc = {l: np.zeros(2 + 2 * len(KS)) for l in LS}; n = 0
        for k, (idx, L) in enumerate(D.b):
            for r, i in enumerate(idx):
                a, m = max(0, int(D.p[i]) - 1), int(D.n[i])
                for q in range(a, m, 128):
                    e = min(m, q + 128)
                    P = logp(lin(rms(X[k][r, q:e].to(DEV)) * on, O)).exp().float()
                    t1 = P.argmax(-1); n += e - q
                    for l in LS:
                        y = lin(rms(keepx[l][k][r, q:e].to(DEV)) * on, O).float()
                        c = acc[l]
                        o = y.topk(KS[-1], -1)[1]
                        c[0] += float((o[:, 0] == t1).sum()); c[1] += float(P.gather(1, o[:, :1]).sum())
                        pm = P.gather(1, o).cumsum(-1); hit = (o == t1[:, None]).float().cumsum(-1)
                        for j, K in enumerate(KS):
                            c[2 + j] += float(hit[:, K - 1].sum()); c[2 + len(KS) + j] += float(pm[:, K - 1].sum())
        say(f"[{k_}] {n}語。途中の層の入口の値から、最後の単語がわかる割合")
        for l in LS:
            c = acc[l] / n
            say(f"  {l}層: 1位が同じ {100 * c[0]:.1f}%、くじで出る確率 {100 * c[1]:.1f}%、上位{KS}に1位が入る " + " ".join(f"{100 * v:.2f}" for v in c[2:2 + len(KS)]) + "、確率の合計 " + " ".join(f"{100 * v:.2f}" for v in c[2 + len(KS):]))
            RESL[f"{k_} {l}"] = c.tolist()
    put(ROOT / "loop" / "lens-result.json", json.dumps({"KS": KS, "R": RESL}, ensure_ascii=False))


# ---- 下書き係
H, NH, KV, FFN = int(env("TR_H", "1024")), 16, 4, int(env("TR_FFN", "3072"))
STEPS = 3  # 続けて予想する語数
T0, TV, TD = 58.6, 8.6, float(env("TR_TD", "3"))  # 本体1回のミリ秒 (V141+e7 の測定から逆算)、確かめる語が1つ増えるごと、下書き1語 (仮)


def rope_at(x, p):  # x: 組 x 頭 x 語 x 次元、p: 位置
    D = x.shape[-1]
    f = 10000.0 ** (-torch.arange(0, D, 2, device=x.device).float() / D)
    t = p.float()[..., None] * f
    c, s = torch.cos(t)[:, None], torch.sin(t)[:, None]
    a, b = x[..., 0::2].float(), x[..., 1::2].float()
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)


class Net(torch.nn.Module):
    def __init__(self, emb, out):
        super().__init__()
        n = torch.nn
        lin_ = lambda a, b: n.Linear(a, b, bias=False)
        self.emb = n.Parameter(emb, requires_grad=False)  # 単語の表は、本体のものを縮めて使う (動かさない)
        self.fc = lin_(PK * len(TAPS), H)
        self.q, self.k, self.v, self.o = lin_(2 * H, H), lin_(2 * H, H // NH * KV), lin_(2 * H, H // NH * KV), lin_(H, H)
        self.gate, self.up, self.down = lin_(H, FFN), lin_(H, FFN), lin_(FFN, H)
        self.n1, self.n2, self.n3, self.n4 = (n.Parameter(torch.ones(H)) for _ in range(4))
        self.head = n.Parameter(out)
        for m in (self.o, self.down):
            n.init.normal_(m.weight, std=.02 / 2 ** .5)

    def nrm(self, x, w):
        x = x.float()
        return x * torch.rsqrt((x ** 2).mean(-1, keepdim=True) + 1e-5) * w

    def part(self, tok, g, p):  # 入口: 問い合わせ・鍵・中身
        B, T = tok.shape
        c = torch.cat((self.nrm(F.embedding(tok, self.emb), self.n1), self.nrm(g, self.n2)), -1)
        q = rope_at(self.q(c).view(B, T, NH, -1).transpose(1, 2), p)
        k = rope_at(self.k(c).view(B, T, KV, -1).transpose(1, 2), p).repeat_interleave(NH // KV, 1)
        return q, k, self.v(c).view(B, T, KV, -1).transpose(1, 2).repeat_interleave(NH // KV, 1).float()

    def rest(self, a, g):
        B, T = g.shape[:2]
        x = g + self.o(a.transpose(1, 2).reshape(B, T, H))
        y = self.nrm(x, self.n3)
        return x + self.down(F.silu(self.gate(y)) * self.up(y))

    def forward(self, f, tok, steps=STEPS):
        """f: 組 x 語 x (3*1024)、tok: 組 x 語。返り値: 歩ごとの隠れた値。歩 j の位置 i は、単語 i+2+j を予想する (単語 i+1+j までは正しいものを入れる)"""
        B, T = tok.shape
        p = torch.arange(T, device=tok.device)[None].expand(B, -1)
        nx = F.pad(tok, (0, STEPS + 1))
        g = self.fc(f)
        q, k, v = self.part(nx[:, 1:T + 1], g, p)
        h = self.rest(F.scaled_dot_product_attention(q, k, v, is_causal=True), g)
        out, K1, V1, Ks, Vs = [h], k, v, [], []
        low = torch.ones((T, T), dtype=torch.bool, device=tok.device).tril()
        eye = torch.eye(T, dtype=torch.bool, device=tok.device)
        for j in range(1, steps):  # j 語目: 本体の値の分 (位置 i まで) と、自分が予想した分だけを見る
            q, k, v = self.part(nx[:, 1 + j:T + 1 + j], h, p + j)
            Ks.append(k); Vs.append(v)
            m = torch.cat([low] + [eye] * j, 1)
            h = self.rest(F.scaled_dot_product_attention(q, torch.cat([K1] + Ks, 2), torch.cat([V1] + Vs, 2), attn_mask=m[None, None]), h)
            out.append(h)
        return out

    def logits(self, h):
        return F.linear(self.nrm(h, self.n4), self.head)


def far(path, key):  # npz の中の大きな表を、メモリに全部は読まずに使う (無圧縮で入っている前提)
    import zipfile
    with zipfile.ZipFile(path) as z:
        i = z.getinfo(key + ".npy")
        if i.compress_type:
            return np.load(path)[key]
    with open(path, "rb") as f:
        f.seek(i.header_offset + 26)
        n, m = np.frombuffer(f.read(4), "<u2")
        f.seek(i.header_offset + 30 + int(n) + int(m))
        v = np.lib.format.read_magic(f)
        sh, fo, dt = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
        return np.memmap(path, dt, "r", f.tell(), sh, "F" if fo else "C")


def read(name, d=None):
    f = (d or DD) / f"{name}.npz"
    z = np.load(f)
    return {k: far(f, k) if k == "f" else z[k] for k in z.files}


def batches(S, bs, rng=None):
    o = [(d, i) for d, s in enumerate(S) for i in range(len(s["p"]))]
    n = np.array([S[d]["off"][i + 1] - S[d]["off"][i] for d, i in o])
    r = np.argsort(n + (rng.uniform(0, 60, len(n)) if rng is not None else 0))
    bl = [r[i:i + bs] for i in range(0, len(r), bs)]
    for b in (rng.permutation(len(bl)) if rng is not None else range(len(bl))):
        it = [o[i] for i in bl[b]]
        L = max(n[i] for i in bl[b])
        f, tok = np.zeros((len(it), L, len(TAPS) * PK), np.float16), np.zeros((len(it), L), np.int64)
        ti, tp, mk = np.zeros((len(it), L + STEPS + 1, TOP), np.int64), np.zeros((len(it), L + STEPS + 1, TOP), np.float32), np.zeros((len(it), L + STEPS + 1), bool)
        for r_, (d, i) in enumerate(it):
            s = S[d]; a, e = s["off"][i], s["off"][i + 1]; m = e - a
            f[r_, :m] = s["f"][a:e].reshape(m, -1); tok[r_, :m] = s["ids"][a:e]
            ti[r_, :m], tp[r_, :m] = s["ti"][a:e], s["tp"][a:e]
            mk[r_, max(1, int(s["p"][i]) - 1):m] = True  # 本体の予想がある位置 (答えの単語を予想するところ)
        yield [torch.from_numpy(x).to(DEV) for x in (f, tok, ti, tp, mk)] + [np.array([S[d]["ja"][i] for d, i in it])]


def looks(net, s, d2t):  # 本体の一番の予想と同じ単語を選べたか (歩ごと)。ja/en 別、自信つき
    rec = []
    for f, tok, ti, tp, mk, ja in batches([s], 8):
        hs = net(f.float(), tok); T = tok.shape[1]
        base = mk[:, 1:T + 1]
        col, conf, same = [], [], []
        for j, h in enumerate(hs):
            cf, a = net.logits(h).float().softmax(-1).max(-1)
            y = ti[:, 1 + j:T + 1 + j, 0]
            col.append((torch.from_numpy(d2t).to(DEV)[a] == y) & mk[:, 1 + j:T + 1 + j]); conf.append(cf)
            same.append((y == F.pad(tok, (0, STEPS + 2))[:, 2 + j:T + 2 + j]) & mk[:, 1 + j:T + 1 + j])  # 書かれている文が、本体の一番の予想と同じか
        m = base
        J = torch.from_numpy(np.asarray(ja, bool))[:, None].expand(-1, T).to(DEV)[m]
        rec.append(torch.stack([J.float()] + [c[m].float() for c in col] + [c[m].float() for c in conf] + [c[m].float() for c in same], 1).cpu())
    return torch.cat(rec).numpy()


def report(r, R):  # 当たる割合と、速さの見込み
    for nm, m in (("日本語", r[:, 0] > 0), ("英語・コード", r[:, 0] < 1), ("全部", r[:, 0] >= 0)):
        q = r[m]
        hit, cf, sm = (q[:, 1 + i * STEPS:1 + (i + 1) * STEPS] for i in range(3)); hit, sm = hit > 0, sm > 0

        def run(th, K):  # 1回あたりの (進む語数, ミリ秒)。2語目からは、そこまで当たっていて、文も本体の予想どおりのところだけで見た割合を掛ける
            gain, tm, go, ok = 1., T0, np.ones(len(q), bool), np.ones(len(q), bool)
            pg = ph = 1.  # ここまで下書きを続けた割合、全部当たった割合
            for j in range(K):
                tm += TD * pg
                c = cf[:, j] >= th
                a_ = float(c[go].mean()) if go.any() else 0.; b_ = float((c & hit[:, j])[ok].mean()) if ok.any() else 0.
                pg *= a_; ph *= b_
                tm += TV * pg; gain += ph
                go, ok = go & c & sm[:, j], ok & c & hit[:, j] & sm[:, j]
            return gain, tm
        ac = [run(0, k + 1)[0] - run(0, k)[0] for k in range(STEPS)]
        say(f"{nm}: 当たり 1語目 {100 * ac[0]:.1f}%、2語続けて {100 * ac[1]:.1f}%、3語続けて {100 * ac[2]:.1f}%")
        best_ = (0, 0, 0)
        for th in np.arange(0, .95, .05):
            for K in range(1, STEPS + 1):
                g_, t_ = run(th, K)
                if 1000 * g_ / t_ > best_[0]:
                    best_ = 1000 * g_ / t_, th, K
        say(f"    速さの見込み {best_[0]:.1f} tok/s (下書きなし {1000 / T0:.1f}、いまの言い回しの表つき 18.9。自信 {best_[1]:.2f} 以上、最大 {best_[2]}語)")
        # llama.cpp と同じ数え方: 自信 (上位10個の中での割合) が 0.45 以上のところだけ下書きしたとき
        g_ = cf[:, 0] >= .45
        say(f"    自信 0.45 以上は全体の {100 * g_.mean():.0f}%、その中の当たり {100 * hit[g_, 0].mean():.0f}%。文が本体の一番の予想どおりなのは {100 * sm[:, 0].mean():.0f}%")
        R[nm] = {"当たり": ac, "見込み": [float(x) for x in best_]}


def train():
    T8, z = Gguf(Q8), np.load(DATA)
    keep = z["keep"]
    dirs = [DD] + [OUT / f"draft-{x}" for x in env("TR_ALSO", "").split(",") if x]
    tr = [read(p.stem, d) for d in dirs for p in sorted(d.glob("tr*.npz"))]
    val, ev = read(env("TR_VAL", "val")), read(env("TR_EV", "ev"))
    only = env("TR_CHECK", "")  # 学習はしないで、学習ずみの下書き係をこの組の文章で確かめる
    if only:
        S = torch.load(sorted(DD.glob("net-*.pt"), key=lambda q: q.stat().st_mtime)[-1], map_location="cpu", weights_only=False)
        net = Net(S["emb"].float(), S["net"]["head"].float())
        net.load_state_dict(S["net"], strict=False)
        for nm in only.split(","):
            say(f"[{nm}] の文章で確かめます")
            report(looks(net.to(DEV), read(nm), S["d2t"]), {})
        return
    # 下書き係が使う単語: 本体の予想によく出るもの
    N = int(env("TR_WORDS", "20480"))
    c = np.zeros(len(keep))
    for s in tr:
        np.add.at(c, s["ti"].ravel(), s["tp"].ravel().astype(np.float64))
    d2t = np.sort(np.argsort(-c)[:N])
    t2d = torch.full((len(keep),), -1, dtype=torch.long); t2d[torch.from_numpy(d2t)] = torch.arange(N); t2d = t2d.to(DEV)
    # 単語の表と出口は、本体のものを縮めたところから始める
    def small(W, take=None):  # 大きさをそろえた W (単語 x 6656) を H 個に縮める
        S = torch.zeros((E, E), device=DEV)
        for i in range(0, len(W), 8192):
            y = W[i:i + 8192].to(DEV).float(); S.addmm_(y.T, y)
        V = torch.linalg.eigh(S)[1][:, -H:]
        w = torch.cat([(W[i:i + 8192].to(DEV).float() @ V) for i in range(0, len(W), 8192)])
        return w / (w ** 2).mean().sqrt()
    O = head(T8, keep)
    out = small(O)[torch.from_numpy(d2t).to(DEV)] * .05
    del O; free()
    em = torch.cat([rms(T8.rows("token_embd.weight", keep[i:i + 1024])).to(BF).cpu() for i in range(0, len(keep), 1024)])
    emb = small(em); del em; free()
    frac, R = float(env("TR_FRAC", "1")), {}
    if frac < 1:
        for s in tr:
            m = max(1, int(len(s["p"]) * frac)); s["p"], s["ja"], s["off"] = s["p"][:m], s["ja"][:m], s["off"][:m + 1]
    torch.manual_seed(1); rng = np.random.default_rng(1)
    with torch.enable_grad():
        net = Net(emb, out.clone()).to(DEV)
        # 入口の値の大きさをそろえる
    ps = [p for p in net.parameters() if p.requires_grad]
    say(f"下書き係の学習 (幅 {H}、使う単語 {N}、学習する数 {sum(p.numel() for p in ps) / 1e6:.0f}M、文章 {sum(len(s['p']) for s in tr)}本)")
    opt = torch.optim.AdamW(ps, lr=1e-3, weight_decay=.02, betas=(.9, .95))
    EP, BS = int(env("TR_EPOCHS", "12")), 8
    total = EP * sum(-(-len(s["p"]) // BS) for s in tr); step, best, keep_ = 0, 1e9, None

    look = lambda s: looks(net, s, d2t)

    def loss(s):  # 予想の外れ具合 (小さいほど良い)
        a = b = 0.
        for f, tok, ti, tp, mk, _ in batches([s], 8):
            for j, h in enumerate(net(f.float(), tok)):
                l, n = kd(h, ti, tp, mk, j)
                a += float(l) * n; b += n
        return a / b

    def kd(h, ti, tp, mk, j):
        T = h.shape[1]
        m = mk[:, 1 + j:T + 1 + j]
        t, p = t2d[ti[:, 1 + j:T + 1 + j][m]], tp[:, 1 + j:T + 1 + j][m]
        p = torch.where(t >= 0, p, 0.)
        q = F.log_softmax(net.logits(h[m]).float(), -1)
        return -(p * q.gather(1, t.clamp_min(0))).sum(-1).mean(), int(m.sum())
    t0 = time.time()
    for ep in range(EP):
        tot = []
        net.train()
        for f, tok, ti, tp, mk, _ in batches(tr, BS, rng):
            for gr in opt.param_groups:
                gr["lr"] = 1e-3 * min(1, (step + 1) / 50) * (.02 + .98 * .5 * (1 + np.cos(np.pi * step / total)))
            with torch.enable_grad(), torch.autocast("cuda" if CUDA else "cpu", dtype=BF):
                f = F.dropout(f.float(), .1)
                l = sum(kd(h, ti, tp, mk, j)[0] * w for j, (h, w) in enumerate(zip(net(f, tok), (1, .7, .5))))
            opt.zero_grad(); l.backward()
            torch.nn.utils.clip_grad_norm_(ps, 1.)
            opt.step(); step += 1; tot.append(float(l.detach()))
        v = loss(val)
        a = look(val)[:, 1].mean()
        say(f"  {ep + 1}/{EP}回目  学習 {np.mean(tot):.3f}  確かめ {v:.3f}  1語目の当たり {100 * a:.1f}%  ({time.time() - t0:.0f}秒、{vram()})")
        if v < best:
            best, keep_ = v, {k: x.detach().cpu().clone() for k, x in net.state_dict().items() if k != "emb"}
    net.load_state_dict(keep_, strict=False)
    r = look(ev)
    report(r, R)
    J = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    J[f"{NAME} 幅{H} 単語{N} 量{frac}"] = R
    put(RES, json.dumps(J, ensure_ascii=False, indent=1))
    if frac == 1:
        save({"net": keep_, "emb": emb.cpu(), "d2t": d2t, "taps": TAPS, "H": H, "FFN": FFN, "KV": KV, "NH": NH}, DD / f"net-{H}-{N}.pt")


def q8(w):  # 32個ごとに倍率1つと 8bit
    b = w.reshape(-1, 32).astype(np.float32)
    s = np.abs(b).max(1) / 127
    o = np.empty(len(b), np.dtype([("d", "<f2"), ("q", "i1", 32)]))
    o["d"] = s; o["q"] = np.rint(b / np.where(s > 0, s, 1)[:, None]).clip(-127, 127)
    return o.tobytes()


def tokenizer_kv(path):  # 本体の gguf から、単語の一覧などの部分をそのまま写す
    import struct
    b = open(path, "rb").read(64 << 20)
    p, out = 24, []
    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(p, t):
        if t == 8:
            return p + 8 + struct.unpack_from("<Q", b, p)[0]
        if t == 9:
            k, n = struct.unpack_from("<IQ", b, p); p += 12
            if k in sz:
                return p + n * sz[k]
            for _ in range(n):
                p = skip(p, k)
            return p
        return p + sz[t]
    for _ in range(struct.unpack_from("<Q", b, 16)[0]):
        a = p
        n = struct.unpack_from("<Q", b, p)[0]; k = b[p + 8:p + 8 + n].decode(); p += 8 + n
        t = struct.unpack_from("<I", b, p)[0]; p = skip(p + 4, t)
        if k.startswith("tokenizer."):
            out.append(b[a:p])
    return out


def export():
    import struct
    f = sorted(DD.glob("net-*.pt"), key=lambda q: q.stat().st_mtime)[-1]
    S, B = torch.load(f, map_location="cpu", weights_only=False), torch.load(DD / "basis.pt", map_location="cpu")
    N, h, ff, kv, nh = {k: v.float() for k, v in S["net"].items()}, S["H"], S["FFN"], S["KV"], S["NH"]
    fc = torch.cat([N["fc.weight"][:, j * PK:(j + 1) * PK] @ B[j].T for j in range(len(S["taps"]))], 1)  # 縮める計算と入口をひとつに
    T = [("fc.weight", fc, 1), ("output_norm.weight", N["n4"], 0), ("output.weight", N["head"], 8), ("token_embd.weight", S["emb"].float(), 8),
         ("blk.0.attn_norm.weight", N["n1"], 0), ("blk.0.attn_norm_2.weight", N["n2"], 0), ("blk.0.ffn_norm.weight", N["n3"], 0),
         ("blk.0.attn_q.weight", N["q.weight"], 8), ("blk.0.attn_k.weight", N["k.weight"], 8), ("blk.0.attn_v.weight", N["v.weight"], 8), ("blk.0.attn_output.weight", N["o.weight"], 8),
         ("blk.0.ffn_gate.weight", N["gate.weight"], 8), ("blk.0.ffn_up.weight", N["up.weight"], 8), ("blk.0.ffn_down.weight", N["down.weight"], 8),
         ("d2t", torch.from_numpy(np.asarray(S["d2t"], np.int64)), 27)]
    s_ = lambda k: struct.pack("<Q", len(k.encode())) + k.encode()
    u = lambda k, v: s_(k) + struct.pack("<II", 4, v)
    fl = lambda k, v: s_(k) + struct.pack("<If", 6, v)
    K = [s_("general.architecture") + struct.pack("<I", 8) + s_("eagle3"), s_("general.name") + struct.pack("<I", 8) + s_("glimmer-" + NAME),
         u("eagle3.block_count", 1), u("eagle3.context_length", 131072), u("eagle3.embedding_length", h), u("eagle3.feed_forward_length", ff),
         u("eagle3.attention.head_count", nh), u("eagle3.attention.head_count_kv", kv), fl("eagle3.attention.layer_norm_rms_epsilon", 1e-5), fl("eagle3.rope.freq_base", 10000.),
         u("eagle3.target_hidden_size", E), s_("eagle3.target_layers") + struct.pack("<IIQ", 9, 5, len(S["taps"])) + struct.pack(f"<{len(S['taps'])}i", *S["taps"])]
    K += tokenizer_kv(find(BASE.partition("+")[0]))
    head_, data, off = b"", [], 0
    for n, w, t in T:
        a = w.numpy()
        d = {0: lambda: a.astype("<f4").tobytes(), 1: lambda: a.astype("<f2").tobytes(), 8: lambda: q8(a), 27: lambda: a.astype("<i8").tobytes()}[t]()
        head_ += s_(n) + struct.pack("<I", a.ndim) + struct.pack(f"<{a.ndim}Q", *a.shape[::-1]) + struct.pack("<IQ", t, off)
        d += b"\0" * (-len(d) % 32); data.append(d); off += len(d)
    b = b"GGUF" + struct.pack("<IQQ", 3, len(T), len(K)) + b"".join(K) + head_
    o = ROOT / "loop" / f"draft-{NAME}.gguf"
    with open(str(o) + ".part", "wb") as g:
        g.write(b + b"\0" * (-len(b) % 32))
        for d in data:
            g.write(d)
    os.replace(str(o) + ".part", o)
    say(f"下書き係を書き出しました: {o.name} ({o.stat().st_size / 2**20:.0f}MB、{f.name})")


def speed():
    import glimmer_loop as L
    L.FLAGS |= {"--spec-draft-p-min", "-td", "-tbd", "-lv", "--no-op-offload"}
    L.ENV |= {"LLAMA_GRAPH_REUSE_DISABLE", "KMP_BLOCKTIME", "MUSE_SLOTS", "MUSE_DRAFT", "MUSE_DRAFT_T", "MUSE_DRAFT_WIN", "MUSE_SPLIT_LOG", "MUSE_PF", "MUSE_FEW", "MUSE_DUMP", "MUSE_DUMP_N", "MUSE_WARM", "MUSE_OUT_D"}
    import socket
    told = False
    while True:  # 会話用の Glimmer が開いているあいだは待つ (両方動くと GPU メモリがあふれる)
        with socket.socket() as k_:
            k_.settimeout(1)
            if k_.connect_ex(("127.0.0.1", 8080)):
                break
        if not told:
            say("会話用の Glimmer が開いています。閉じると測定を始めます"); told = True
        if L.rest.stopped():
            sys.exit(3)
        time.sleep(5)
    import glimmer_fast as gf
    temp = float(env("TR_TEMP", "0"))
    cmd_ = gf.command
    gf.command = lambda *a, **k: [x for x in cmd_(*a, **k) if x != "-"]  # 値のいらない設定は「--設定=-」と書く
    if temp > 0:  # ふだんの会話と同じランダムさで測る (種は固定)
        def post(base, prompt, n):
            b = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": temp, "top_p": .95, "top_k": 64, "seed": 7, "cache_prompt": False}).encode()
            q = gf.urllib.request.Request(base + "/v1/chat/completions", b, {"Content-Type": "application/json"})
            with gf.urllib.request.urlopen(q, timeout=1200) as r:
                return json.load(r)["timings"]
        gf.post = post
    exe = env("TR_EXE", "")  # loop に置いた自作の llama-server を使う (公式のものは変えない)
    if exe:
        import shutil
        L.TR.mkdir(exist_ok=True); shutil.copy2(L.safe(exe), L.TR / "muse-test.exe"); gf.SERVER = L.TR / "muse-test.exe"
    j0 = json.loads((L.LOOP / env("TR_JOB", "job-197.json")).read_text(encoding="utf-8"))
    J = json.loads(RES.read_text(encoding="utf-8")) if RES.exists() else {}
    for c in env("TR_TRY", "none 99:3:0.45 0:3:0.45 99:1:0.3").split():
        j = json.loads(json.dumps(j0))
        if env("TR_DLL", ""):
            j["dll"] = env("TR_DLL", "")
        c_, _, ex = c.partition("/")  # 「/」のあとは、追加の設定 (小文字は llama-server の設定、大文字は環境変数)。例 0:1:0.4/-td=6,KMP_BLOCKTIME=0
        for kv in ex.split(",") if ex else []:
            k, v = kv.split("=", 1); v = v.replace("+", ",")
            j["env" if k[0].isupper() else "args"][k] = v
        for k in ("MUSE_SPLIT_LOG", "MUSE_DUMP"):
            if k in j["env"]:
                j["env"][k] = str(L.LOOP / j["env"][k])
        if c_ != "none":
            gl, n, pm = c_.split(":")
            j["args"].update({"--spec-type": "ngram-mod,ngram-cache,draft-eagle3", "--model-draft": f"draft-{NAME}.gguf", "-ngld": gl, "--spec-draft-n-max": n, "--spec-draft-p-min": pm})
        if env("TR_ASK", ""):
            j["ask"] = json.loads((L.LOOP / "job-186.json").read_text(encoding="utf-8"))["ask"]
        lf = L.LOOP / "server.log"; at = lf.stat().st_size if lf.exists() else 0
        try:
            r = L.speed(j)
        except L.Again:
            sys.exit(4)
        with open(lf, "rb") as g:  # この回の分だけ読む
            g.seek(at if lf.stat().st_size >= at else 0); log = g.read().decode("utf-8", "replace")
        if "-lv" in ex:
            (L.LOOP / "draft-trace.log").write_text(log[-6000000:], encoding="utf-8")
        sp = j["env"].get("MUSE_SPLIT_LOG")
        if sp and os.path.exists(sp):  # 1語ずつの計算の内訳だけを短くまとめる
            for b in Path(sp).read_text(encoding="utf-8").split("== ")[1:]:
                x = b.splitlines(); h = x[0].split()
                if h[1] in ("1", "2", "64", "32") and int(h[3]) > 5:
                    q = [y.split() for y in x[1:]]
                    f_ = lambda kind, i: sum(float(y[i]) for y in q if y[1] == kind)
                    say(f"    {h[1]}語 {h[3]}回: 全部 {h[5]}ms、CPU計算 {f_('CPU', 5):.1f}、GPUを待つ {f_('CPU', 3):.1f} (最後 {q[-1][3]})、GPUへ渡す {f_('GPU', 3):.1f}+{f_('GPU', 5):.1f}、単語選び {q[-1][5]}、はじめ {q[0][5]}")
            os.remove(sp)
        mem = [x.split("=")[-1].strip() for x in log.splitlines() if "CUDA0" in x and "buffer size" in x]
        fl = L.LOOP / j["env"].get("MUSE_FFN_LOG", "-")
        if sp and fl.exists():
            say("    CPUの1層: " + fl.read_text(encoding="utf-8", errors="replace").strip())
        if sp:
            say(f"    GPUメモリ: {mem}、{r['gpu']}")
        st = [x[-260:] for x in log.splitlines() if "statistics" in x or "acceptance" in x]
        bad = [x[-200:] for x in log.splitlines() if "error" in x.lower() or "failed" in x.lower()][:6]
        R = {k: {q: r["result"][k].get(q) for q in ("predicted_per_second", "predicted_n", "draft_n", "draft_n_accepted", "predicted_ms")} for k in ("new", "edit")} if r["result"] else None
        if r["answers"]:
            a = r["answers"]
            R = {**(R or {}), "質問の平均": sum(v["predicted_per_second"] for v in a) / len(a), "質問": [{q: v.get(q) for q in ("predicted_per_second", "predicted_n", "draft_n", "draft_n_accepted", "text")} for v in a]}
        J[f"速さ {NAME} {c}{' 自作' if exe else ''}{f' 温度{temp:g}' if temp else ''}" + (" 質問" if r["answers"] else "")] = {"結果": R, "記録": st, "エラー": bad, "gpu": r["gpu"]}
        put(RES, json.dumps(J, ensure_ascii=False, indent=1))
        say(f"下書き係 {c}: " + (f"会話 {R['new']['predicted_per_second']:.2f}、修正 {R['edit']['predicted_per_second']:.2f} tok/s、下書き {R['new']['draft_n']} 当たり {R['new']['draft_n_accepted']} / {R['new']['predicted_n']}語" if r["result"] else f"動きませんでした {bad}"))


def main():
    s = env("TR_STAGE", "train")
    if s in ("collect", "train", "lens"):
        begin()
    DD.mkdir(parents=True, exist_ok=True)
    {"collect": collect, "train": train, "export": export, "speed": speed, "lens": lens}[s]()


if __name__ == "__main__":
    main()
