#!/usr/bin/env python3
"""自作の形式の詰め方と、GPU の計算の確かめ。f15 = 1.56bit、f20 = 2.06bit、f30 = 3.06bit (f15 の符号を2枚重ねる)。並びは src/gpu/p15.cuh と fast.cuh
TR_MODE=p15: 乱数の重みを詰めて、GPU の計算 (glimmer/llama-r/all4.cubin) と、ふつうの掛け算をくらべる。速さも測る。TR_STAGE=kernels なら、計算の作り方くらべ"""
from glimmer_core import *
from glimmer_lab import Mod, timing

U0, U1 = 126 / 1.6805, 127 / 1.6976  # 段の大きさ → int8 の倍率 (偶数行、奇数行)
T0, T1 = (-126, -65, -37, -17, 17, 37, 65, 126), (-127, -67, -40, -8, 8, 40, 67, 127)
J_ = torch.arange(32); COL = 4 * (2 * (J_ & 3) + (J_ >> 4)) + ((J_ >> 2) & 3)  # j ビット目に入れる列


def words(own):
    """選んだビット (列の組 B × 行 R × 256) → 32bit の語 (行の組 R/2 × 32個ごと 8B × 3: A, B, C)"""
    B, R, _ = own.shape; o = torch.empty((R // 2, 8 * B, 3), dtype=torch.int32, device=own.device); c, s = COL.to(own.device), torch.arange(32, device=own.device)
    for i in range(0, R, 2048):
        v = own[:, i:i + 2048].transpose(0, 1).reshape(-1, 8 * B, 32)[:, :, c].long(); e, d = v[0::2], v[1::2]
        for k, x in enumerate((e & 1, d & 1, d >> 1)):
            w = (x << s).sum(-1); o[i // 2:i // 2 + len(w), :, k] = torch.where(w >= 1 << 31, w - (1 << 32), w).to(torch.int32)
    return o


UNIT2 = 1 / 64  # 2枚重ねの倍率の単位 (src/gpu/p15.cuh の P15_UNIT)


def two_(a, b):
    """2つの倍率 (int8 の1目盛りぶん) → (上の9bit、下の7bit)。9bit = 指数4・仮数5 (2^-21 〜 2^-5)、7bit = 1枚目の何倍か、指数2・仮数5 (1/16 〜 1)。返り値には、丸めたあとの2つの倍率も付ける"""
    f = lambda v, z, m: ((v.contiguous().float().view(torch.int32) - z).double() / 2**18).round().clamp(0, m).int()
    g = lambda c, z: ((c << 18) + z).view(torch.float32)
    p = f((a / UNIT2).clamp_min(1e-9), 0x38000000, 511); a1 = g(p, 0x38000000); q = f((b / UNIT2 / a1).clamp_min(1e-9), 0x3d800000, 127)
    return p, q, a1 * UNIT2, a1 * UNIT2 * g(q, 0x3d800000)


def head_(sc, sc2=None):
    """倍率 (B × R) → 4行ごとに [列の組ごとに 4行ぶんの 16bit]。1枚なら 16bit の小数、2枚なら、2つの倍率を 9bit と 7bit に詰めたもの"""
    f = lambda v: (lambda s: (s[0::2].div_(U0), s[1::2].div_(U1), s)[2])(v.T.contiguous().clone())
    a = f(sc); o = a.to(torch.float16).view(torch.int16).int() & 0xffff
    if sc2 is not None:
        p, q, _, _ = two_(a, f(sc2)); o = p * 128 + q
    return quad(o)


def quad(o):  # 行 × 列の組 の 16bit の数 → 4行ごとに、列の組ごとに4行ぶん
    o = torch.where(o >= 1 << 15, o - (1 << 16), o).to(torch.int16)
    return o.view(len(o) // 4, 4, -1).transpose(1, 2).contiguous().view(torch.uint8).view(len(o) // 4, -1)


def pack20(own, sc):
    """2.06bit (tr3) の新しい並び。4行ごとに [列の組ごとに4行ぶんの倍率][(A0 B0 A1 B1) を32個ごとに][(A2 B2 A3 B3) を32個ごとに]。中身のビットは glimmer_make.pack と同じ"""
    import glimmer_make as gm
    o = gm.pack(own, sc); R, B = len(o), o.shape[1] // 66; w = o[:, 2 * B:].contiguous().view(R // 4, 2, 2, 8 * B, 8).transpose(2, 3)
    return torch.cat((o[:, :2 * B].contiguous().view(R // 4, 4, B, 2).transpose(1, 2).reshape(R // 4, -1), w.reshape(R // 4, -1)), 1).view(-1)


def pack(parts, R, B):
    """parts: [(1枚目の選び, 倍率)] か [(1枚目の選び, 倍率), (2枚目の選び, 倍率)]。返り値: 入れ物 (バイト列)。並びは src/gpu/p15.cuh"""
    w = [words(o).view(R // 4, 2, 8 * B, 3).transpose(1, 2) for o, _ in parts]  # 4行 × 32個ごと × 行の組 × (A, B, C)
    q = torch.stack(w, 3).reshape(R // 4, 8 * B, 3, -1)  # 行の組 → 枚 → A B C の順に並べて、3つの面に分ける
    return torch.cat((head_(parts[0][1], parts[1][1] if len(parts) == 2 else None), q.transpose(1, 2).contiguous().view(torch.uint8).view(R // 4, -1)), 1).view(-1)


def near(s1, s2):
    """詰めたあとに GPU で使われる2つの倍率 (確かめ用)"""
    u = torch.ones(s1.shape[1], device=s1.device); u[0::2], u[1::2] = U0, U1
    _, _, a, b = two_(s1 / u, s2 / u)
    return a * u, b * u


def q81(y):  # GPU の入力と同じ形 (32個ごとに、半精度の倍率2つ + int8 × 32)
    v = y.view(-1, 32); d = v.abs().amax(1, keepdim=True) / 127; q = (v / d.clamp_min(1e-30)).round().to(torch.int8); d = d.to(torch.float16)
    return torch.cat((torch.cat((d, d), 1).contiguous().view(torch.uint8), q.view(torch.uint8)), 1).contiguous(), (q.float() * d.float()).view(y.shape)


def speed():
    """掛け算の作り方くらべ (loop/fast-test.cubin)。キャッシュに残らないように、別の場所に置いた同じ重みを順番に使って測る"""
    import glimmer_lab as lab, glimmer_remake as re_, glimmer_make as gm
    enc = re_.Enc(); M, OLD_ = Mod(ROOT / "loop" / "fast-test.cubin"), Mod(ROOT / "loop" / "tr3-run.cubin"); torch.manual_seed(4); bad = 0
    say("くらべる形: f<形式>_<一度に計算する行>_<レジスタの上限>。tr3 は今の会話版の計算")
    for R, C, nm, fu in ((19968, 6656, "gate＋up", 1), (6656, 19968, "down", 0), (4096, 6656, "注意 q・gate", 0), (6656, 4096, "注意 o", 0)):
        B, nch = C // 256, C // 32; nw = (nch + 31) // 32; y = torch.randn(8, C, device=DEV); qs, yq = zip(*[q81(v) for v in y]); qb, yq = torch.cat(qs).contiguous(), torch.stack(yq)
        for f in ("f15", "f20", "f30"):
            mats = [made(enc, f, R, B, gm) for _ in range(1 + fu)]
            n = len(mats[0][0]); K = max(2, -(-60_000_000 // (n * (1 + fu)))); X = [[m[0].clone() for m in mats] for _ in range(K)]; res = []
            ref = (yq @ mats[0][1].T) * (F.silu(yq @ mats[1][1].T) if fu else 1)
            V = [(f"{f}_256_72g", 256, 1)] + ([("f30_64_96g", 64, 1)] if f == "f30" else []) if fu else [(f"{f}_256_48", 256, 1)] + ([(f"{f}_256_96", 256, 1)] if f != "f15" else []) + [(f"{f}_128_72", 128, 1), (f"{f}_64_72", 64, 1)]
            if f == "f20":
                V.append(("tr3_mv1g" if fu else "tr3_mv1", 256, 1)); Y = [[torch.randint(0, 256, (n,), dtype=torch.uint8, device=DEV) for _ in range(1 + fu)] for _ in range(K)]  # 乱数のまま (速さだけ)
            for v, rb, nc in V + ([(f"{f}_n{k}", 256, k) for k in (2, 4)] if not fu else []):
                m, L = (OLD_, Y) if v.startswith("tr3") else (M, X); k, g = m.fn(v), nc == 1 and fu; d = torch.empty((nc, R), device=DEV); c = [0]

                run = [m.prep(k, (R // rb, 1, 1), (32, nw, 1), nw * nc * 64 * 4 * (2 if g else 1), [a[0], a[-1], qb, d, B, nch, nch, R, 2]) for a in L]

                def go():
                    run[c[0] % K](); c[0] += 1
                go(); torch.cuda.synchronize(); e = float((d - ref[:nc]).abs().max() / ref[:nc].abs().max()) if m is M else 0.
                t = timing(go); bad += e > 3e-3; res.append(f"{v} {'' if e < 3e-3 else f'違い{e:.0e} '}{t:.3f}ms ({n * (1 + fu) / 1e6 / t:.0f}GB/秒)")
            say(f"{nm} ({n * (1 + fu) / 1e6:.1f}MB): " + "  ".join(res)); del X, mats, ref; Y = None; free()
    say(f"おわり。違いが大きいもの {bad}個")


def fd(d):
    """ggml の割り算用の3つの数 (init_fastdiv_values)"""
    L = 0
    while (1 << L) < d:
        L += 1
    return (((1 << 32) * ((1 << L) - d) // d + 1) & 0xffffffff, L, d)


WIDE, RBS, RBW = 4, 64, 128  # down で一度に計算できる語の数、注意の1語・down の1語で一度に計算する行 (src/gpu/proxy.c と同じ)


def made(enc, f, R, B, gm):
    """乱数で作った、形式 f の重み。返り値: 詰めたバイト列、ふつうの小数の重み"""
    rnd = lambda: torch.randint(0, 4, (B, R, 256), dtype=torch.uint8, device=DEV) & torch.tensor([3 if f == "f20" else 1, 3], dtype=torch.uint8, device=DEV).repeat(R // 2)[None, :, None]
    o1, s1 = rnd(), (torch.rand(B, R, device=DEV) * .01 + .005).to(torch.float16).float()
    if f == "f20":
        return pack20(o1, s1), enc.undo(2, o1, s1 * gm.UNIT)
    if f == "f15":
        return pack([(o1, s1)], R, B), enc.undo(1.5, o1, s1)
    o2, s2 = rnd(), s1 * (.3 + .2 * torch.rand(B, R, device=DEV)); t1, t2 = near(s1, s2)
    return pack([(o1, s1), (o2, s2)], R, B), enc.undo(1.5, o1, t1) + enc.undo(1.5, o2, t2)


TYPE = {"f20": 16, "f30": 18, "f15": 19}  # 入れ物にする ggml の型の番号


def batch(M, enc, U3, gm, nt=64):
    """まとめて計算 (mmq、64語): 回転つきの int8 化と掛け算"""
    import glimmer_lab as lab, glimmer_remake as re_
    q6, nul, bad = ctypes.c_int64, ctypes.c_void_p, 0
    for R, C, nm in ((19968, 6656, "gate・up"), (6656, 19968, "down"), (6656, 4096, "注意 o")):
        x = torch.randn(nt, C, device=DEV) * torch.exp(torch.randn(C, device=DEV)); t = lab.had(x * re_.SG[C], 1); B = C // 256
        for f in ("f15", "f20", "f30"):
            d4 = f != "f15"; y = torch.zeros((C // 128, nt, 144), dtype=torch.uint8, device=DEV); k = M.fn("rot_m1" if d4 else "rot_m2")
            g1 = M.prep(k, (C // 256, nt, 1), (256, 1, 1), 1024, [x, y, q6(C), q6(C), q6(nt)]); g1(); torch.cuda.synchronize(); tr = timing(g1)
            d = y[..., :16].contiguous().view(torch.float32) if d4 else y[..., :16].contiguous().view(torch.float16)[..., 0::2].float()  # 128個ごとに4つ
            v = (y[..., 16:].contiguous().view(torch.int8).float().view(C // 128, nt, 4, 32) * d[..., None]).permute(1, 0, 2, 3).reshape(nt, C)
            e1 = float(((v - t).view(nt, -1, 32).abs() / (t.view(nt, -1, 32).abs().amax(-1, keepdim=True) / 127)).max()); bad += e1 > .6
            z, w = made(enc, f, R, B, gm)
            k = M.fn(f"_Z9mul_mat_qIL9ggml_type{TYPE[f]}ELi64ELb0EL9ggml_prec30ELb0ELb0EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_")
            M.ok(M.cu.cuFuncSetAttribute(k, 8, 48384)); dst, tmp, one = torch.empty((nt, R), device=DEV), torch.empty(64 * 256 * 128, device=DEV), U3(*fd(1))
            go = M.prep(k, (R // 128, 1, 1), (32, 8, 1), 48384, [z, nul(0), y, nul(0), nul(0), dst, tmp, nul(0), 0, ctypes.c_float(0), nul(0), nul(0), U3(*fd(B)), R, nt, B, nt, R, one, one, 0, 0, 0, one, one, 0, 0, 0, one, U3(0, 0, 0), 0])
            go(); torch.cuda.synchronize(); u = v @ w.T; e = float((dst - u).abs().max() / u.abs().max()); bad += e > 1e-2; tt = timing(go)
            say(f"まとめて {nt}語 {nm} {f}: 違い {e:.0e}、{tt:.3f}ms (1語 {tt / nt * 1e3:.1f}マイクロ秒)。回転 違い {e1:.2f} 目盛り、{tr * 1e3:.0f}マイクロ秒")
            del w, z, dst, tmp, y, u, v, d, go, g1; free()
    return bad


def enc_():
    """2枚をいっしょに選ぶ圧縮 (loop/enc8.cubin) の確かめ: 作り物のつながりのある入力で、順番に選ぶときと誤差・時間をくらべる"""
    import glimmer_remake as re_, glimmer_make as gm
    enc = re_.Enc(); torch.manual_seed(1)
    for R, C in ((6656, 4096), (19968, 6656)):
        x = (torch.randn(2 * C, C, device=DEV) * torch.exp(-torch.arange(C, device=DEV) * 5.7 / C)) @ torch.linalg.qr(torch.randn(C, C, device=DEV))[0] + .05 * torch.randn(2 * C, C, device=DEV)
        H = x.T @ x / len(x); del x; w = torch.randn(R, C, device=DEV) * .01; free()
        for nm, rs, j in (("2.06bit", (2,), False), ("3.06bit 順番", (1.5, 1.5), False), ("3.06bit いっしょ", (1.5, 1.5), True)):
            re_.JOINT = j; fc = gm.Fac([H.flip(0, 1).contiguous()]); torch.cuda.synchronize(); t = time.time(); P, q = enc.encode(w, fc, rs); torch.cuda.synchronize(); t = time.time() - t
            u = sum(enc.undo(z, o, s) for z, (o, s) in zip(rs, P)); e = float((((q - w) @ H) * (q - w)).sum() / ((w @ H) * w).sum()); say(f"{R}×{C} {nm}: 誤差 {e:.4f}、戻した重みとの違い {float((u - q).abs().max() / w.abs().max()):.1e}、{t:.0f}秒 {vram()}"); del P, q, u, fc; free()
        del H, w; free()


def main():
    """会話で使う計算のファイル (llama-r/all4.cubin) の確かめ。DLL (src/gpu/proxy.c) と同じ選び方で、全部の形を、ふつうの掛け算とくらべる"""
    begin()
    if env("TR_STAGE", "") == "kernels":
        return speed()
    if env("TR_STAGE", "") == "enc":
        return enc_()
    import glimmer_lab as lab, glimmer_remake as re_, glimmer_make as gm, hashlib
    from glimmer_ora import hadamard
    enc = re_.Enc(); M = Mod(ROOT / "glimmer" / "llama-r" / "all4.cubin"); torch.manual_seed(1); bad = 0
    lab.HAD = hadamard(DEV); re_.signs(); f = M.fn("rot_q8"); q6, u3 = ctypes.c_int64, type("u3", (ctypes.Structure,), {"_fields_": [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]})
    for n in (6656, 4096, 19968):  # 入力の回転と int8 化が、PyTorch の回転と同じになるか
        h = hashlib.md5(bytes((re_.SG[n] > 0).to(torch.uint8).cpu().tolist())).hexdigest(); m = []
        for nc in (1, 8):
            x = torch.randn(nc, n, device=DEV) * torch.exp(torch.randn(n, device=DEV)); o = torch.zeros((nc, n // 32, 36), dtype=torch.uint8, device=DEV)
            go = M.prep(f, (n // 256, nc, 1), (256, 1, 1), 1024, [x, o, q6(n), q6(n), q6(0), q6(0), q6(n), nc, u3(1, 0, 1)])
            go(); torch.cuda.synchronize(); d = o[..., :2].contiguous().view(torch.float16).float(); v = (o[..., 4:].contiguous().view(torch.int8).float() * d).view(nc, n)
            t = lab.had(x * re_.SG[n], 1); t32 = t.view(nc, -1, 32); e = float(((v.view(nc, -1, 32) - t32).abs() / (t32.abs().amax(-1, keepdim=True) / 127)).max()); bad += e > .6
            sm = float((o[..., 2:4].contiguous().view(torch.float16).float()[..., 0] - v.view(nc, -1, 32).sum(-1)).abs().max() / v.abs().max()); m.append(f"{nc}語 違い {e:.2f} 目盛り (0.5 まで正しい)、合計のずれ {sm:.1e}、{timing(go) * 1e3:.1f}マイクロ秒")
        say(f"回転 {n}個 (符号 {h[:8]}): " + "  ".join(m))
    for R, C, nm in ((19968, 6656, "gate・up"), (6656, 19968, "down"), (4096, 6656, "注意 q・gate"), (6656, 4096, "注意 o")):
        B, nch, wide = C // 256, C // 32, C > 8192; nw = (nch + 31) // 32; y = torch.randn(8, C, device=DEV); qs, yq = zip(*[q81(v) for v in y]); qb, yq = torch.cat(qs).contiguous(), torch.stack(yq)
        for f in ("f15", "f20", "f30"):
            (x, w), (x2, w2) = made(enc, f, R, B, gm), made(enc, f, R, B, gm); ref, n = yq @ w.T, len(x); K = max(2, -(-60_000_000 // n)); X = [x.clone() for _ in range(K)]; r = []
            for nc in (1, 2, 3, 4, 5, 6, 7, 8):
                if wide and nc > WIDE:
                    continue
                s = nc == 1 and not wide and R <= 8192; rb = RBS if s else RBW if nc == 1 and wide else 256; k = M.fn(f"{f}_mv{nc}" + ("s" if s else "w" if nc == 1 and wide else "")); d = torch.empty((nc, R), device=DEV); c = [0]
                run = [M.prep(k, (R // rb, 1, 1), (32, nw, 1), nw * nc * 64 * 4, [a, a, qb, d, B, nch, nch, R, 2]) for a in X]

                def go():
                    run[c[0] % K](); c[0] += 1
                go(); torch.cuda.synchronize(); e = float((d - ref[:nc]).abs().max() / ref[:nc].abs().max()); bad += e > 3e-3; t = timing(go); r.append(f"{nc}語 {'' if e < 3e-3 else f'違い{e:.0e} '}{t:.3f}ms ({n / 1e6 / t:.0f}GB/秒)")
            if nm == "gate・up":
                d = torch.empty(R, device=DEV); go = M.prep(M.fn(f"{f}_mv1g"), (R // 256, 1, 1), (32, nw, 1), nw * 2 * 64 * 4, [x, x2, qb, d, B, nch, nch, R, 2]); go(); torch.cuda.synchronize(); t = ref[0] * F.silu(yq[0] @ w2.T)
                e = float((d - t).abs().max() / t.abs().max()); bad += e > 3e-3; t = timing(go); r.append(f"いっしょに {'' if e < 3e-3 else f'違い{e:.0e} '}{t:.3f}ms ({2 * n / 1e6 / t:.0f}GB/秒)")
            say(f"{nm} {f} ({n / 1e6:.1f}MB): " + "  ".join(r)); del x, x2, w, w2, X, run, ref; free()
    bad += batch(M, enc, u3, gm)
    say(f"確かめ 終わり: 違いが大きいもの {bad}個")


if __name__ == "__main__":
    main()
