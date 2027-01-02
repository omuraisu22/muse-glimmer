#!/usr/bin/env python3
"""自作の形式 その3 (1.5bit の符号、1枚か2枚重ね。src/gpu/p15.cuh) の、詰め方と、GPU の計算の確かめ。
TR_MODE=p15: 乱数の重みを詰めて、GPU の計算と、ふつうの掛け算をくらべる。速さも測る。結果は loop/p15-test.json"""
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


def head_(sc, sc2=None):
    """倍率 (B × R) → 4行ごとに [列の組ごとに 4行ぶんの 16bit]。1枚なら 16bit の小数、2枚なら、2つの倍率を 9bit と 7bit に詰めたもの"""
    f = lambda v: (lambda s: (s[0::2].div_(U0), s[1::2].div_(U1), s)[2])(v.T.contiguous().clone())
    a = f(sc); o = a.to(torch.float16).view(torch.int16).int() & 0xffff
    if sc2 is not None:
        b = f(sc2); p = ((-7.5 - a.clamp_min(1e-12).log2()) * 512 / 12.5).round().clamp(0, 511); a1 = torch.exp2(-7.5 - p * 12.5 / 512)
        o = (p * 128 + ((a1 / b.clamp_min(1e-12)).log2() * 32).round().clamp(0, 127)).int()
    o = torch.where(o >= 1 << 15, o - (1 << 16), o).to(torch.int16)
    return o.view(len(o) // 4, 4, -1).transpose(1, 2).contiguous().view(torch.uint8).view(len(o) // 4, -1)


def pack(parts, R, B):
    """parts: [(1枚目の選び, 倍率)] か [(1枚目の選び, 倍率), (2枚目の選び, 倍率)]。返り値: 入れ物 (バイト列)。並びは src/gpu/p15.cuh"""
    w = [words(o).view(R // 4, 2, 8 * B, 3).transpose(1, 2) for o, _ in parts]  # 4行 × 32個ごと × 行の組 × (A, B, C)
    q = torch.stack(w, 3).reshape(R // 4, 8 * B, 3, -1)  # 行の組 → 枚 → A B C の順に並べて、3つの面に分ける
    return torch.cat((head_(parts[0][1], parts[1][1] if len(parts) == 2 else None), q.transpose(1, 2).contiguous().view(torch.uint8).view(R // 4, -1)), 1).view(-1)


def near(s1, s2):
    """詰めたあとに GPU で使われる、2枚目の倍率 (確かめ用)。1枚目も 9bit に丸められる"""
    u = torch.ones(s1.shape[1], device=s1.device); u[0::2], u[1::2] = U0, U1
    p = ((-7.5 - (s1 / u).clamp_min(1e-12).log2()) * 512 / 12.5).round().clamp(0, 511); a = torch.exp2(-7.5 - p * 12.5 / 512); q = ((a / (s2 / u).clamp_min(1e-12)).log2() * 32).round().clamp(0, 127)
    return a * u, a * torch.exp2(-q / 32) * u


def q81(y):  # GPU の入力と同じ形 (32個ごとに、半精度の倍率2つ + int8 × 32)
    v = y.view(-1, 32); d = v.abs().amax(1, keepdim=True) / 127; q = (v / d.clamp_min(1e-30)).round().to(torch.int8); d = d.to(torch.float16)
    return torch.cat((torch.cat((d, d), 1).contiguous().view(torch.uint8), q.view(torch.uint8)), 1).contiguous(), (q.float() * d.float()).view(y.shape)


def fd(d):
    """ggml の割り算用の3つの数 (init_fastdiv_values)"""
    L = 0
    while (1 << L) < d:
        L += 1
    return (((1 << 32) * ((1 << L) - d) // d + 1) & 0xffffffff, L, d)


def batch(enc, rnd, U3, nt=64):
    """まとめて計算 (mmq、64語): 回転つきの int8 化と、1枚・2枚重ね・2.06bit の掛け算"""
    import glimmer_lab as lab, glimmer_remake as re_
    M = Mod(ROOT / "glimmer" / "llama-r" / "all4.cubin"); q6, nul, bad = ctypes.c_int64, ctypes.c_void_p, 0
    for R, C, nm in ((19968, 6656, "gate・up"), (6656, 19968, "down"), (6656, 4096, "注意 o")):
        x = torch.randn(nt, C, device=DEV) * torch.exp(torch.randn(C, device=DEV)); t = lab.had(x * re_.SG[C], 1)
        for two in (0, 1):
            B = C // 256; y = torch.zeros((C // 128, nt, 144), dtype=torch.uint8, device=DEV); f = M.fn("rot_m1" if two else "rot_m2")
            g1 = lambda: M.go(f, (C // 256, nt, 1), (256, 1, 1), 1024, [x, y, q6(C), q6(C), q6(nt)]); g1(); torch.cuda.synchronize(); tr = timing(g1)
            d = y[..., :16].contiguous().view(torch.float32) if two else y[..., :16].contiguous().view(torch.float16)[..., 0::2].float()  # 128個ごとに4つ
            v = (y[..., 16:].contiguous().view(torch.int8).float().view(C // 128, nt, 4, 32) * d[..., None]).permute(1, 0, 2, 3).reshape(nt, C)
            e1 = float(((v - t).view(nt, -1, 32).abs() / (t.view(nt, -1, 32).abs().amax(-1, keepdim=True) / 127)).max()); bad += e1 > .6
            o1, s1 = rnd(B, R), torch.rand(B, R, device=DEV) * .01 + .005; P = [(o1, s1)]; t1 = s1
            if two:
                P.append((rnd(B, R), s1 * (.3 + .2 * torch.rand(B, R, device=DEV)))); t1, t2 = near(s1, P[1][1])
            w = enc.undo(1.5, o1, t1)
            if two:
                w += enc.undo(1.5, P[1][0], t2)
            z = pack(P, R, B); del o1, s1, P
            k = M.fn(f"_Z9mul_mat_qIL9ggml_type{18 if two else 19}ELi64ELb0EL9ggml_prec30ELb0ELb0EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPvPfPKf11ggml_glu_opfSD_SD_5uint3iiiiiSF_SF_iiiSF_SF_iiiSF_SF_S0_")
            M.ok(M.cu.cuFuncSetAttribute(k, 8, 83200)); dst, tmp, one = torch.empty((nt, R), device=DEV), torch.empty(64 * 256 * 128, device=DEV), U3(*fd(1))
            go = lambda: M.go(k, (R // 256, 1, 1), (32, 4, 1), 83200, [z, nul(0), y, nul(0), nul(0), dst, tmp, nul(0), 0, ctypes.c_float(0), nul(0), nul(0), U3(*fd(B)), R, nt, B, nt, R, one, one, 0, 0, 0, one, one, 0, 0, 0, one, U3(0, 0, 0), 0])
            go(); torch.cuda.synchronize(); u = v @ w.T; e = float((dst - u).abs().max() / u.abs().max()); bad += e > 1e-2; tt = timing(go)
            say(f"まとめて {nt}語 {nm} {'2枚' if two else '1枚'}: 違い {e:.0e}、{tt:.3f}ms (1語 {tt / nt * 1e3:.1f}マイクロ秒)。回転 違い {e1:.2f} 目盛り、{tr * 1e3:.0f}マイクロ秒")
            del w, z, dst, tmp, y, u, v, d; free()
    return bad


def main():
    begin()
    from glimmer_remake import Enc
    enc = Enc(); M = Mod(ROOT / "loop" / "p15-run.cubin"); OLD_ = Mod(ROOT / "loop" / "tr3-run.cubin"); torch.manual_seed(1); out, bad = {}, 0
    rnd = lambda b, r: torch.randint(0, 4, (b, r, 256), dtype=torch.uint8, device=DEV) & torch.tensor([1, 3], dtype=torch.uint8, device=DEV).repeat(r // 2)[None, :, None]
    # 入力の回転と int8 化 (rot_q8) が、PyTorch の回転と同じになるか
    import glimmer_lab as lab, glimmer_remake as re_, hashlib
    from glimmer_ora import hadamard
    lab.HAD = hadamard(DEV); re_.signs(); f = M.fn("rot_q8"); q6, u3 = ctypes.c_int64, type("u3", (ctypes.Structure,), {"_fields_": [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]})
    for n in (6656, 4096, 19968):
        h = hashlib.md5(bytes((re_.SG[n] > 0).to(torch.uint8).cpu().tolist())).hexdigest()
        for nc in (1, 3, 8):
            x = torch.randn(nc, n, device=DEV) * torch.exp(torch.randn(n, device=DEV)); o = torch.zeros((nc, n // 32, 36), dtype=torch.uint8, device=DEV)
            go = lambda: M.go(f, (n // 256, nc, 1), (256, 1, 1), 1024, [x, o, q6(n), q6(n), q6(0), q6(0), q6(n), nc, u3(1, 0, 1)])
            go(); torch.cuda.synchronize(); d = o[..., :2].contiguous().view(torch.float16).float(); v = (o[..., 4:].contiguous().view(torch.int8).float() * d).view(nc, n)
            t = lab.had(x * re_.SG[n], 1); t32 = t.view(nc, -1, 32); e = float(((v.view(nc, -1, 32) - t32).abs() / (t32.abs().amax(-1, keepdim=True) / 127)).max()); bad += e > .6
            sm = float((o[..., 2:4].contiguous().view(torch.float16).float()[..., 0] - v.view(nc, -1, 32).sum(-1)).abs().max() / v.abs().max())
            say(f"回転 {n}個 × {nc}語: 違い {e:.2f} 目盛り (0.5 まで正しい)、合計のずれ {sm:.1e}、{timing(go) * 1e3:.1f}マイクロ秒  符号 {h[:8]}")
    for R, C, nm in ((19968, 6656, "gate・up"), (6656, 19968, "down"), (4096, 6656, "注意 q・gate"), (6656, 4096, "注意 o")):
        B = C // 256; G_ = R // 256; nch = C // 32; nw = (nch + 31) // 32
        for two in (0, 1):
            mats, pre = [], "p30" if two else "p15"
            for _ in range(2 if nm == "gate・up" else 1):
                o1, s1 = rnd(B, R), torch.rand(B, R, device=DEV) * .01 + .005; P = [(o1, s1)]; t1 = s1
                if two:
                    P.append((rnd(B, R), s1 * (.3 + .2 * torch.rand(B, R, device=DEV)))); t1, t2 = near(s1, P[1][1])
                x = pack(P, R, B); w = enc.undo(1.5, o1, t1)
                if two:
                    w += enc.undo(1.5, P[1][0], t2)
                mats.append((x, w)); del o1, s1, P
            x, w = mats[0]; r = {}; assert len(x) == R * C // 256 * (98 if two else 50), (nm, two, len(x))
            for nc in (1, 2, 3, 4, 5, 8):
                if C > 8192 and nc > (3 if two else 5):
                    continue
                y = torch.randn(nc, C, device=DEV); qs, yq = zip(*[q81(v) for v in y]); qb = torch.cat(qs).contiguous(); d = torch.empty((nc, R), device=DEV); f = M.fn(f"{pre}_mv{nc}")
                go = lambda: M.go(f, (G_, 1, 1), (32, nw, 1), nw * nc * 64 * 4, [x, x, qb, d, B, nch, nch, R, 2])
                go(); torch.cuda.synchronize(); t = torch.stack(yq) @ w.T; e = float((d - t).abs().max() / t.abs().max()); r[nc] = (e, timing(go)); bad += e > 3e-3
            if nm == "gate・up":
                x2, w2 = mats[1]; y = torch.randn(C, device=DEV); qb, yq = q81(y); d = torch.empty(R, device=DEV); f = M.fn(f"{pre}_mv1g")
                go = lambda: M.go(f, (G_, 1, 1), (32, nw, 1), nw * 2 * 64 * 4, [x, x2, qb, d, B, nch, nch, R, 2])
                go(); torch.cuda.synchronize(); t = (w @ yq) * F.silu(w2 @ yq); e = float((d - t).abs().max() / t.abs().max()); r["いっしょに"] = (e, timing(go)); bad += e > 3e-3
                z = torch.randint(0, 256, (2, R, B * 66), dtype=torch.uint8, device=DEV); z[:, :, :2 * B] = torch.full((R, B), 1e-3, dtype=torch.float16, device=DEV).view(torch.uint8).view(R, -1); f2 = OLD_.fn("tr3_mv1g")
                za, zb = z[0].contiguous(), z[1].contiguous(); go2 = lambda: OLD_.go(f2, (G_, 1, 1), (32, nw, 1), nw * 64 * 4 * 2, [za, zb, qb, d, B, nch, nch, R, 2]); tt = timing(go2); say(f"  くらべ: 今の 2.06bit (gate+up、{2 * za.numel() / 1e6:.1f}MB) {tt:.3f}ms ({2 * za.numel() / 1e6 / tt:.0f}GB/秒)"); del z, za, zb
            mb = len(x) / 1e6
            say(f"{nm} {'2枚' if two else '1枚'} ({mb:.1f}MB): " + "  ".join(f"{n}{'語' if isinstance(n, int) else ''} 違い{e:.0e} {t:.3f}ms ({(mb if isinstance(n, int) else 2 * mb) / t:.0f}GB/秒)" for n, (e, t) in r.items())); out[f"{nm} {two + 1}枚"] = {str(a): b for a, b in r.items()}
            del mats, x, w; free()
    bad += batch(enc, rnd, u3)
    put(ROOT / "loop" / "p15-test.json", json.dumps(out, ensure_ascii=False, indent=1)); say(f"確かめ 終わり: 違いが大きいもの {bad}個")


if __name__ == "__main__":
    main()
