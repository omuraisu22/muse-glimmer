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
    """倍率 (B × R) → 行の組ごとに [偶数行 × B][奇数行 × B]。1枚なら 16bit の小数、2枚なら、2つの倍率を 9bit と 7bit に詰めたもの。一部だけ2枚のときは、sc2 の 0 のところを1枚とみなす"""
    f = lambda v: (lambda s: (s[0::2].div_(U0), s[1::2].div_(U1), s)[2])(v.T.contiguous().clone())
    a = f(sc); o = a.to(torch.float16).view(torch.int16).int() & 0xffff
    if sc2 is not None:
        b = f(sc2); p = ((-7.5 - a.clamp_min(1e-12).log2()) * 512 / 12.5).round().clamp(0, 511); a1 = torch.exp2(-7.5 - p * 12.5 / 512)
        q = ((a1 / b.clamp_min(1e-12)).log2() * 32).round().clamp(0, 127); v = (p * 128 + q).int(); o = torch.where(b > 0, v, o)
    o = torch.where(o >= 1 << 15, o - (1 << 16), o).to(torch.int16)
    return o.view(len(o) // 2, -1).contiguous().view(torch.uint8).view(len(o) // 2, -1)


def pack(parts, R, B):
    """parts: [(1枚目の選び, 倍率), (2枚目の選び, 倍率)]。2枚目が一部だけなら、うしろの行の組か列の組の分だけ。
    返り値: 入れ物 (バイト列)、(rlo, clo)。rlo: 1枚だけの行の組の数 (行で分けないなら -1)、clo: 1枚だけの列の組の数"""
    o1, s1 = parts[0]; u8 = lambda w: w.contiguous().view(torch.uint8).view(len(w), -1)
    if len(parts) == 1:
        return torch.cat((head_(s1), u8(words(o1))), 1).view(-1), (-1, B)
    o2, s2 = parts[1]; b2, r2 = o2.shape[0], o2.shape[1]
    w1, w2 = words(o1), words(o2); h = head_(s1, F.pad(s2, (R - r2, 0, B - b2, 0)))
    if r2 == R:  # 列で分ける (全部2枚なら clo=0)
        c = 8 * (B - b2); two = torch.cat((w1[:, c:], w2), 2)
        return torch.cat((h, u8(w1[:, :c]), u8(two)), 1).view(-1), (-1, B - b2)
    lo = (R - r2) // 2; two = torch.cat((w1[lo:], w2), 2)
    return torch.cat((torch.cat((h[:lo], u8(w1[:lo])), 1).view(-1), torch.cat((h[lo:], u8(two)), 1).view(-1))), ((R - r2) // 256, B)


def near(s1, s2):
    """詰めたあとに GPU で使われる、2枚目の倍率 (確かめ用)。1枚目も 9bit に丸められる"""
    u = torch.ones(s1.shape[1], device=s1.device); u[0::2], u[1::2] = U0, U1
    p = ((-7.5 - (s1 / u).clamp_min(1e-12).log2()) * 512 / 12.5).round().clamp(0, 511); a = torch.exp2(-7.5 - p * 12.5 / 512); q = ((a / (s2 / u).clamp_min(1e-12)).log2() * 32).round().clamp(0, 127)
    return a * u, a * torch.exp2(-q / 32) * u


def q81(y):  # GPU の入力と同じ形 (32個ごとに、半精度の倍率2つ + int8 × 32)
    v = y.view(-1, 32); d = v.abs().amax(1, keepdim=True) / 127; q = (v / d.clamp_min(1e-30)).round().to(torch.int8); d = d.to(torch.float16)
    return torch.cat((torch.cat((d, d), 1).contiguous().view(torch.uint8), q.view(torch.uint8)), 1).contiguous(), (q.float() * d.float()).view(y.shape)


def main():
    begin()
    from glimmer_remake import Enc
    enc = Enc(); M = Mod(ROOT / "loop" / "p15-run.cubin"); OLD_ = Mod(ROOT / "loop" / "tr3-run.cubin"); torch.manual_seed(1); out, bad = {}, 0
    rnd = lambda b, r: torch.randint(0, 4, (b, r, 256), dtype=torch.uint8, device=DEV) & torch.tensor([1, 3], dtype=torch.uint8, device=DEV).repeat(r // 2)[None, :, None]
    for R, C, nm in ((19968, 6656, "gate・up"), (6656, 19968, "down"), (4096, 6656, "注意 q・gate"), (6656, 4096, "注意 o")):
        B = C // 256; G_ = R // 256; down = nm == "down"
        for kind in ("1枚", "2枚") + (("3分の1だけ2枚", "半分だけ2枚") if R * C > 6656 * 4096 else ()):
            k = {"1枚": 0, "2枚": 1, "3分の1だけ2枚": 1 / 3, "半分だけ2枚": .5}[kind]; b2, r2 = (round(B * k), R) if down or k in (0, 1) else (B, round(G_ * k) * 256)
            mats = []
            for _ in range(2 if nm == "gate・up" else 1):
                o1, s1 = rnd(B, R), torch.rand(B, R, device=DEV) * .01 + .005; P = [(o1, s1)]
                if k:
                    P.append((rnd(b2, r2), s1[B - b2:, R - r2:] * (.3 + .2 * torch.rand(b2, r2, device=DEV))))
                x, (rlo, clo) = pack(P, R, B); t1 = s1.clone()
                if k:
                    t1[B - b2:, R - r2:], t2 = near(s1[B - b2:, R - r2:], P[1][1])
                w = enc.undo(1.5, o1, t1)
                if k:
                    w[R - r2:, C - 256 * b2:] += enc.undo(1.5, P[1][0], t2)
                mats.append((x, w, rlo, clo)); del o1, s1, P
            x, w, rlo, clo = mats[0]; r = {}
            assert len(x) == R * C // 256 * (50 + 48 * k if k not in (0, 1) else (50, 98)[k]), (nm, kind, len(x))
            for nc in (1, 2, 4, 8):
                y = torch.randn(nc, C, device=DEV); qs, yq = zip(*[q81(v) for v in y]); qb = torch.cat(qs).contiguous(); d = torch.empty((nc, R), device=DEV); nch = C // 32; nw = (nch + 31) // 32; f = M.fn(f"p15_mv{nc}")
                go = lambda: M.go(f, (G_, 1, 1), (32, nw, 1), nw * nc * 64 * 4, [x, x, qb, d, B, nch, nch, R, 0, rlo, clo, rlo])
                go(); torch.cuda.synchronize(); t = torch.stack(yq) @ w.T; e = float((d - t).abs().max() / t.abs().max()); r[nc] = (e, timing(go)); bad += e > 2e-3
            if nm == "gate・up":
                x2, w2, rl2, _ = mats[1]; y = torch.randn(C, device=DEV); qb, yq = q81(y); d = torch.empty(R, device=DEV); f = M.fn("p15_mv1g")
                go = lambda: M.go(f, (G_, 1, 1), (32, nw, 1), nw * 2 * 64 * 4, [x, x2, qb, d, B, nch, nch, R, 0, rlo, clo, rl2])
                go(); torch.cuda.synchronize(); t = (w @ yq) * F.silu(w2 @ yq); e = float((d - t).abs().max() / t.abs().max()); r["いっしょに"] = (e, timing(go)); bad += e > 2e-3
            mb = len(x) / 1e6
            say(f"{nm} {kind} ({mb:.1f}MB): " + "  ".join(f"{n}{'語' if isinstance(n, int) else ''} 違い{e:.0e} {t:.3f}ms ({(mb if n != 'いっしょに' else 2 * mb) / t:.0f}GB/秒)" for n, (e, t) in r.items())); out[f"{nm} {kind}"] = {str(a): b for a, b in r.items()}
            del mats, x, w; free()
    put(ROOT / "loop" / "p15-test.json", json.dumps(out, ensure_ascii=False, indent=1)); say(f"確かめ 終わり: 違いが大きいもの {bad}個")


if __name__ == "__main__":
    main()
