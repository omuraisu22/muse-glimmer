#!/usr/bin/env python3
"""V110 の FFN のうち IQ2_XXS の重みを、同じ容量の自作の形式 (トレリス) に圧縮し直す。注意の重みは変えない。
1. 文章を流しながら、1層ずつ順番に圧縮する。前の層までの新しい重みを通った入力に合わせる
2. 最後の答えのずれを、今の 20tok/s版と比べる
3. 良くなっていれば、新しいモデルのファイルを組み立てる (V110 の写し + 新しい重み)
読むだけ: V110、D: の Q8_0、llama-20 の補助ファイル、glimmer/fix/flow.pt。書くのは glimmer/tr/ と、新しいモデル (名前に TR が付く)、loop/tr-result.json だけ。
途中で止めても、次に起動すると続きから始まる。全画面のゲームが始まったら休む (glimmer-tr.bat が続きから始める)。
"""
import ctypes, json, os, shutil, sys, time
from pathlib import Path
os.environ.setdefault("RETUNE_OUT", str(Path(os.environ.get("RETUNE_ROOT", r"C:\MuseWorkspace")) / "glimmer" / "tr"))
import numpy as np
import torch
import torch.nn.functional as F
import glimmer_fix as fx
from glimmer_fix import AT, BF, DATA, DEV, E, FF, G, LAYERS, NF, NORM, OLD, OUT, Q8, ROOT, SPARSE, TN, Gguf, Sparse, att, decode, ffn, free, lin, put, rms, rope, say, vram

HERE = Path(__file__).resolve().parent
CUBIN = Path(os.environ.get("TR_CUBIN", str(HERE / "loop" / "tr3-enc.cubin")))
FLOW = Path(os.environ.get("TR_FLOW", str(G / "fix" / "flow.pt")))
NAME = os.environ.get("TR_NAME", "V130")
RES = ROOT / "loop" / "tr-result.json"
GAMMA = float(os.environ.get("TR_GAMMA", "0.35"))  # 大きな成分への偏りをどのくらい残すか
ITERS = int(os.environ.get("TR_ITERS", "2"))
SWEEPS = int(os.environ.get("TR_SWEEPS", "1"))  # 全部の列を決めたあと、ほかの列の誤差を見ながら決め直す回数
FULL = os.environ.get("TR_FULL", "1") == "1"  # down (19968列) の入力どうしの関係を、分けずに全部使う
CAL = int(os.environ.get("TR_CAL", "152"))  # 圧縮に使う文章の数
LEND = int(os.environ.get("TR_END", str(LAYERS)))  # 動作確認用
ONLY = os.environ.get("TR_ONLY", "")  # 動作確認用: この文字を含む重みだけ
MAG = [7, 13, 27, 36, 52, 65, 85, 127]  # 8段の大きさ (tr3-mag.h と同じ)
UNIT = 127 / 2.131999969482422
LEV = torch.tensor([-v for v in reversed(MAG)] + MAG, dtype=torch.float32, device=DEV)
BIT = torch.arange(32, device=DEV)
COL = 4 * (2 * (BIT & 3) + (BIT >> 4)) + ((BIT >> 2) & 3)  # j ビット目に入れる列
CUDA = DEV.type == "cuda"


class Encoder:
    """enc3.cu を動かす。GPU では nvcuda.dll から直接、作業場では同じ答えになる CPU 版 (enc3.so)"""

    def __init__(self):
        self.L = (LEV / UNIT).contiguous()
        if not CUDA:
            self.lib = ctypes.CDLL(os.environ["TR_EMU"])
            self.lib.setcode(0x48, 0x11, 0xc0, 0x41)
            return
        torch.zeros(1, device=DEV)
        self.cu = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        self.mod, self.fn = ctypes.c_void_p(), ctypes.c_void_p()
        self.img = CUBIN.read_bytes() + b"\0"
        self.ok(self.cu.cuModuleLoadData(ctypes.byref(self.mod), self.img))
        self.ok(self.cu.cuModuleGetFunction(ctypes.byref(self.fn), self.mod, b"enc3"))

    @staticmethod
    def ok(e):
        if e:
            raise RuntimeError(f"CUDA のエラー {e}")

    def run(self, W, Fb, M, D, sc, own, Er):
        R = len(W)
        if not CUDA:
            p = [ctypes.c_void_p(t.data_ptr()) for t in (W, Fb, M, D, self.L, sc, own, Er)]
            self.lib.enc_block3(p[0], p[1], ctypes.c_int64(R), *p[2:], ITERS, 2)
            return
        t = torch.empty((2, R, 256), device=DEV), torch.empty((R, 256), dtype=torch.uint8, device=DEV)
        a = [ctypes.c_void_p(x.data_ptr()) for x in (W, Fb, M, D, self.L, sc, own, Er, t[0][0], t[0][1], t[1])] + [ctypes.c_int(ITERS)]
        v = (ctypes.c_void_p * len(a))(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in a])
        self.ok(self.cu.cuLaunchKernel(self.fn, R // 256, 1, 1, 256, 1, 1, 0, None, v, None))


class Fac:
    """H = M D M^T (M は対角1の上三角)。前の列の誤差を、後ろの列で打ち消す順番。逆順の下三角 L のまま持つ"""

    def __init__(self, Hr):  # Hr は [逆順の H]。使い終わったらすぐに手放す (19968列だと1枚1.6GB)。見直しに使うときだけ残す
        L, info = torch.linalg.cholesky_ex(Hr[0])
        self.Hr = Hr[0] if SWEEPS and len(L) <= E else None
        Hr.clear()
        if int(info):
            raise RuntimeError("分解できませんでした")
        d = L.diagonal().clone()
        L /= d
        self.L, self.D, self.C = L, (d ** 2).flip(0).contiguous(), len(d)

    def col(self, a):
        C = self.C
        return (self.L[C - a:, C - a - 256:C - a].flip(0, 1).contiguous() if a else None), self.L[C - a - 256:C - a, C - a - 256:C - a].flip(0, 1).contiguous(), self.D[a:a + 256].contiguous()


def ridge(H, a, lam):  # 対角を少し足す。H は書きかえる
    d = H.diagonal().clone()
    H *= 1 - a
    H.diagonal().copy_(d + lam * d.mean())
    return H


def power(H, g):  # 大きな成分への偏りをならす。返り値は逆順
    ev, V = torch.linalg.eigh(H)
    k = (ev / ev.mean()).clamp_min(1e-6) ** g
    H = (V * k) @ V.T
    return ridge(H, .02, .02).flip(0, 1).contiguous()


ENC = Encoder()


def encode(w, facs):
    """w: 行×列 (float32)。facs: [(列のはじめ, Fac), ...]。返り値: 入れ物 (行×バイト)"""
    R, C = w.shape
    assert R % 256 == 0 and C % 256 == 0
    Er = torch.empty((R, C), device=DEV)
    own = torch.empty((C // 256, R, 256), dtype=torch.uint8, device=DEV)
    sc = torch.zeros((C // 256, R), device=DEV)
    for c0, fc in facs:
        for b in range(fc.C // 256):
            a, k = b * 256, (c0 + b * 256) // 256
            M1, Mb, Db = fc.col(a)
            Fb = (Er[:, c0:c0 + a] @ M1).contiguous() if a else torch.zeros((R, 256), device=DEV)
            W, e = w[:, c0 + a:c0 + a + 256].contiguous(), torch.empty((R, 256), device=DEV)
            ENC.run(W, Fb, Mb, Db, sc[k], own[k], e)
            Er[:, c0 + a:c0 + a + 256] = e
            if CUDA and b % 8 == 7:
                torch.cuda.synchronize()
        if fc.Hr is not None:
            H = fc.Hr.flip(0, 1)
            for _ in range(SWEEPS):
                for b in range(fc.C // 256):
                    a, k = c0 + b * 256, (c0 + b * 256) // 256
                    s_ = slice(b * 256, b * 256 + 256)
                    Hb = H[s_, s_].contiguous()
                    L = torch.linalg.cholesky(Hb.flip(0, 1)); d = L.diagonal().clone()
                    M, D = (L / d).flip(0, 1).contiguous(), (d ** 2).flip(0).contiguous()
                    old = Er[:, a:a + 256].contiguous()
                    g = Er[:, c0:c0 + fc.C] @ H[:, s_] - old @ Hb  # ほかの列の誤差が、この256列に与える影響
                    Fb = (torch.linalg.solve_triangular(M.T, g.T, upper=False).T / D).contiguous()
                    W, e, o, s = w[:, a:a + 256].contiguous(), torch.empty((R, 256), device=DEV), torch.empty((R, 256), dtype=torch.uint8, device=DEV), torch.zeros(R, device=DEV)
                    ENC.run(W, Fb, M, D, s, o, e)
                    J = lambda x: (((x @ Hb) * x).sum(1) + 2 * (x * g).sum(1)).view(-1, 256).sum(1)
                    better = (J(e) < J(old)).repeat_interleave(256)  # 256行のまとまりごとに、良くなったときだけ
                    Er[:, a:a + 256] = torch.where(better[:, None], e, old)
                    own[k] = torch.where(better[:, None], o, own[k]); sc[k] = torch.where(better, s, sc[k])
    del Er
    return pack(own, sc / UNIT)


def pack(own, sc):  # 1行 = [倍率 (16bitの小数) × B] + [32個ごとに A, B (32bitずつ)]
    B, R, _ = own.shape
    o = torch.empty((R, B * 66), dtype=torch.uint8, device=DEV)
    o[:, :2 * B] = sc.T.contiguous().to(torch.float16).view(torch.uint8).view(R, 2 * B)
    for i in range(0, R, 1024):
        v = own[:, i:i + 1024].transpose(0, 1).reshape(-1, 8 * B, 32)[:, :, COL].long()
        w = torch.stack((((v & 1) << BIT).sum(-1), ((v >> 1) << BIT).sum(-1)), -1)
        o[i:i + 1024, 2 * B:] = torch.where(w >= 1 << 31, w - (1 << 32), w).to(torch.int32).view(len(v), -1).contiguous().view(torch.uint8)
    return o


def dense(b, dtype=BF):  # 入れ物 → 重み。GPU の計算 (tr3.cuh) と同じ読み方
    R, B = b.shape[0], b.shape[1] // 66
    o = torch.empty((R, B * 256), dtype=dtype, device=DEV)
    inv = torch.argsort(COL)
    for i in range(0, R, 1024):  # 256行ごとに独立しているので、1024行ずつでよい
        v = b[i:i + 1024].to(DEV); n = len(v)
        w = v[:, 2 * B:].contiguous().view(torch.int32).view(n, 8 * B, 2, 1)
        x = ((w >> BIT.to(torch.int32)) & 1).to(torch.uint8)[..., inv]
        A, Q = x[:, :, 0].reshape(n // 256, 256, -1), x[:, :, 1].reshape(n // 256, 256, -1)
        up = lambda y, k: F.pad(y, (0, 0, k, 0))[:, :256]  # k 行前
        a1, a3, a4, b2, b4 = up(A, 1), up(A, 3), up(A, 4), up(Q, 2), up(Q, 4)
        lv = ((Q ^ a1 ^ a4) << 3) | ((A ^ a4 ^ b4) << 2) | ((a1 ^ a3) << 1) | (b2 ^ a4)
        d = v[:, :2 * B].contiguous().view(torch.float16).view(n, B, 1).float()
        o[i:i + 1024] = (LEV[lv.long()].view(n, B, 256) * d).view(n, -1).to(dtype)
    return o


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fx.rest.clear(); fx.rest.watch(fx.leave)
    if CUDA:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        for _ in range(4):
            mem = torch.cuda.mem_get_info()[0] / 2**30
            say(f"GPUメモリの空き {mem:.1f}GB")
            if mem >= 4.6:
                break
            say("少し足りません。Glimmer やゲームを閉じてください。30秒後にもう一度見ます。"); time.sleep(30)
    A, T8 = Gguf(OLD), Gguf(Q8)
    z = np.load(DATA)
    cal, val, ev, held, keep = (z[k] for k in ("calib", "val", "ev", "held", "keep"))
    evp, evj = z["evp"], z["evj"]
    if fx.TEST:
        cal, val, ev, held, evp, evj = cal[:6, :TN], val[:1, :TN], ev[[0, 7], :TN], held[:0, :TN], np.full(2, TN // 2), evj[[0, 7]]
    ids = np.concatenate([cal, val, ev, held])
    ns, nd = len(cal) + len(val), len(ids)
    ntr = min(CAL, ns - 1)
    first = np.concatenate([np.random.default_rng(3).integers(1, TN // 2, ns), evp, np.full(len(held), 32)]).clip(1)
    first[ntr:ns] = np.maximum(first[ntr:ns], min(32, TN // 2))
    part = torch.from_numpy(np.arange(TN)[None] >= first[:, None])
    jp = np.array(list(evj) + ([1] * 7 + [0] * (len(held) - 7) if len(held) else [])).astype(bool)
    todo = [n for n, (d, t, _) in A.t.items() if t == 16 and ".ffn_" in n and ONLY in n]
    say(f"圧縮し直す重み {len(todo)}枚、合わせて {sum(A.size(n) for n in todo) / 2**30:.2f}GB (容量は変わりません)。文章 {ntr}本")
    f = OUT / "state.pt"
    if f.exists():
        st = torch.load(f)
        l0, X, info = st["l"], st["x"], st["info"]
    else:
        pos = np.full(1 << 18, -1, np.int64); d, t, _ = A.t["token_embd.weight"]
        pos[keep if d[1] == len(keep) else np.arange(d[1])] = np.arange(d[1])
        uni, inv = np.unique(ids, return_inverse=True)

        def table(g, idx):
            d, t, _ = g.t["token_embd.weight"]; rb = d[0] // fx.TYPES[t][1] * fx.TYPES[t][2]
            return torch.cat([decode(g.raw("token_embd.weight", int(i) * rb, rb), [d[0], 1], t).float() for i in idx]).cpu()
        eq, have = table(T8, uni), pos[uni] >= 0
        eq[torch.from_numpy(have)] = table(A, pos[uni][have])
        l0, X, info = 0, rms(eq)[torch.from_numpy(inv.reshape(-1))].view(nd, TN, E).to(BF), {}
    sp, t_all, l_first = Sparse(SPARSE), time.time(), l0
    tr, te = range(0, ntr), range(ns, nd)
    for l in range(l0, LEND):
        t0 = time.time()
        n_ = lambda x: f"blk.{l}.{x}.weight"
        g = {x: decode(A.raw(n_(x)), *A.t[n_(x)][:2]) for x in NORM}

        def redo(xs, w, inp, C):
            """xs の重みを圧縮し直す。inp(i, k): i〜i+k本目の文章の、重みへの入力 (トークン×C)"""
            xs = [x for x in xs if n_(x) in todo]
            if not xs:
                return
            new = [x for x in xs if not (OUT / n_(x)).exists()]
            facs = None
            if new:
                def gram(a, c):  # 入力どうしの関係。大きいものは、はじめから逆順で作る
                    H, n = torch.zeros((c, c), device=DEV), 0
                    for i in tr[::4]:
                        y = inp(i, min(4, ntr - i)).view(-1, TN, C)[:, 4:, a:a + c].reshape(-1, c).float()
                        if c > E:
                            y = y.flip(1)
                        H.addmm_(y.T, y); n += len(y)
                    H /= n
                    return [ridge(H, .1, .2)] if c > E else [power(H, GAMMA)]
                facs = []
                for a, c in [(0, C)] if C <= E or FULL else [(a, E) for a in range(0, C, E)]:
                    facs.append((a, Fac(gram(a, c)))); free()
            ty = torch.cat([inp(i, 1)[4::7].float() for i in te])
            for x in xs:
                w8 = decode(T8.raw(n_(x)), *T8.t[n_(x)][:2]).float()
                r = ty @ w8.T; s = float((r ** 2).sum())
                e0 = float(((ty @ w[x].float().T - r) ** 2).sum()) / s
                p = OUT / n_(x)
                if x in new:
                    b = encode(w8, facs)
                    with open(str(p) + ".part", "wb") as o:
                        o.write(memoryview(b.cpu().numpy()).cast("B"))
                    os.replace(str(p) + ".part", p)
                    del b
                q = dense(torch.from_numpy(np.fromfile(p, np.uint8)).view(A.t[n_(x)][0][1], -1))
                info[n_(x)] = (round(e0, 5), round(float(((ty @ q.float().T - r) ** 2).sum()) / s, 5))
                w[x] = q
                del w8, r, q
                free()

        w = {x: decode(A.raw(n_(x)), *A.t[n_(x)][:2]).to(BF) for x in AT}
        ya = lambda i, k: (rms(X[i:i + k].to(DEV)) * g["attn_norm"]).reshape(-1, E)
        redo(("attn_q", "attn_k", "attn_v", "attn_gate"), w, ya, E)
        redo(("attn_output",), w, lambda i, k: fx.heads(rms(X[i:i + k].to(DEV)) * g["attn_norm"], {**g, **w}).reshape(-1, 4096), 4096)
        for i in range(0, nd, 8):
            X[i:i + 8] = att(X[i:i + 8].to(DEV).float(), g, w).to(BF).to(X.device)
        del w; free()
        w = {x: decode(A.raw(n_(x)), *A.t[n_(x)][:2]).to(BF) for x in FF}
        yf = lambda i, k: (rms(X[i:i + k].to(DEV)) * g["ffn_norm"]).reshape(-1, E)
        redo(("ffn_gate", "ffn_up"), w, yf, E)
        redo(("ffn_down",), w, lambda i, k: F.silu(lin(yf(i, k), w["ffn_gate"])) * lin(yf(i, k), w["ffn_up"]), NF)
        zs = sp.load(l) if l in sp.l else None
        for i in range(0, nd, 4):
            x = X[i:i + 4].to(DEV).float()
            if zs is None:
                y = ffn(x, g, w)
            else:
                y = rms(x) * g["ffn_norm"]
                o = torch.where(part[i:i + 4, :, None].to(DEV), Sparse.run(zs, y, w["ffn_gate"]), lin(F.silu(lin(y, w["ffn_gate"])) * lin(y, w["ffn_up"]), w["ffn_down"]))
                y = x + rms(o, 1e-8) * g["post_ffw_norm"]
            X[i:i + 4] = y.to(BF).to(X.device)
        del w, zs; free()
        m = [f"{x} {info[n_(x)][0]:.4f}→{info[n_(x)][1]:.4f}" for x in AT + FF if n_(x) in info]
        say(f"{l + 1}/{LAYERS}層 ({time.time() - t0:.0f}秒、あと約{(time.time() - t_all) / (l + 1 - l_first) * (LEND - l - 1) / 60:.0f}分、{vram()})  " + "  ".join(m))
        if l % 4 == 3 or l == LEND - 1:
            torch.save(dict(l=l + 1, x=X, info=info), str(f) + ".part"); os.replace(str(f) + ".part", f)
    if LEND < LAYERS:
        return
    T = torch.load(FLOW, mmap=True)["t"]
    keep_, tail = keep, fx.Tail.__new__(fx.Tail)
    tail.A = A; tail.on = decode(A.raw("output_norm.weight"), *A.t["output_norm.weight"][:2]); tail.no = len(keep)
    d = T8.t["output.weight"][0]; rb = d[0] // 32 * 34

    def rows():
        for i in range(0, d[1], 16384):
            n = min(16384, d[1] - i); k = keep_[(keep_ >= i) & (keep_ < i + n)] - i
            yield T8.raw("output.weight", i * rb, n * rb).reshape(n, rb)[k]
    c = G / "fix" / "cache" / "output"
    tail.o = np.memmap(c, np.uint8, "c") if c.exists() else fx.disk("output", rows)
    sel = np.concatenate([np.arange(ntr, ns), np.arange(ns, nd)])
    r = tail.score(X[sel].to(DEV), T[sel], first[sel], None); a, r = r[:ns - ntr], r[ns - ntr:]
    R = {"名前": NAME, "選ぶ用": float(a[:, 0].mean()), "日本語": [float(r[jp, 0].mean()), 100 * float(r[jp, 1].mean())], "英語・コード": [float(r[~jp, 0].mean()), 100 * float(r[~jp, 1].mean())], "文章ごと": r.tolist(), "誤差": info}
    put(RES, json.dumps(R, ensure_ascii=False, indent=1))
    old = ROOT / "loop" / "fix-result.json"
    b = json.loads(old.read_text(encoding="utf-8")).get("今の20 tok/s版") if old.exists() else None
    if b:
        say(f"今の20 tok/s版   選ぶ用 {b['選ぶ用']:.4f}  日本語 ずれ {b['日本語'][0]:.4f} 一致 {b['日本語'][1]:.1f}%  英語・コード ずれ {b['英語・コード'][0]:.4f} 一致 {b['英語・コード'][1]:.1f}%")
    say(f"自作の形式 {NAME}   選ぶ用 {R['選ぶ用']:.4f}  日本語 ずれ {R['日本語'][0]:.4f} 一致 {R['日本語'][1]:.1f}%  英語・コード ずれ {R['英語・コード'][0]:.4f} 一致 {R['英語・コード'][1]:.1f}%")
    if b and R["選ぶ用"] >= b["選ぶ用"]:
        say("良くならなかったので、モデルは作りません。"); return
    o = G / f"Muse-Glimmer-1.5-30B-TR-{NAME}.gguf"
    if not o.exists():
        say("新しいモデルを書き出しています (約8GB)")
        p = Path(str(o) + ".part")
        shutil.copyfile(OLD, p)
        with open(p, "r+b") as h:
            for n in todo:
                b_ = (OUT / n).read_bytes()
                assert len(b_) == A.size(n), n
                h.seek(A.base + A.t[n][2]); h.write(b_)
        os.replace(p, o)
    say(f"できました: {o.name} (合計 {(time.time() - t_all) / 60:.0f}分)。Claude に「おわった」と伝えてください。")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n止めました。もう一度起動すると続きから始まります。")
    except Exception:
        import traceback
        say(traceback.format_exc())
        sys.exit(1)
