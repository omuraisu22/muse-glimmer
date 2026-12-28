#!/usr/bin/env python3
"""自作の形式の、GPU での計算が合っているかと、速さを調べる。モデルは使わず、適当な数字で試す。結果は loop/gputest.json"""
import ctypes, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import glimmer_tr as tr
from glimmer_fix import rest, leave

LOOP = tr.ROOT / "loop"
DEV = tr.DEV
cu = tr.ENC.cu
ok = tr.Encoder.ok


class Mod:
    def __init__(self, f):
        self.img, self.m = f.read_bytes() + b"\0", ctypes.c_void_p()
        ok(cu.cuModuleLoadData(ctypes.byref(self.m), self.img))

    def fn(self, name):
        f = ctypes.c_void_p()
        ok(cu.cuModuleGetFunction(ctypes.byref(f), self.m, name.encode()))
        return f


class U3(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint), ("y", ctypes.c_uint), ("z", ctypes.c_uint)]


class Fusion(ctypes.Structure):
    _fields_ = [("x_bias", ctypes.c_void_p), ("gate", ctypes.c_void_p), ("gate_bias", ctypes.c_void_p), ("x_scale", ctypes.c_void_p), ("gate_scale", ctypes.c_void_p), ("glu_op", ctypes.c_int), ("glu_limit", ctypes.c_float),
                ("shared_up", ctypes.c_void_p), ("shared_gate", ctypes.c_void_p), ("shared_dst", ctypes.c_void_p), ("stride", ctypes.c_uint), ("bias_type", ctypes.c_int)]


def launch(f, grid, block, shmem, args):
    v = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in args])
    ok(cu.cuLaunchKernel(f, *grid, *block, shmem, None, v, None))


P, I = lambda t: ctypes.c_void_p(t.data_ptr() if t is not None else None), ctypes.c_int


def slow(m, nc, fused, small, x, gate, y, dst, R, K):  # もとの計算と同じ呼び方
    f = m.fn(f"_Z13mul_mat_vec_qIL9ggml_type16ELi{nc}ELb{int(fused)}ELb{int(small)}ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePvS0_jj5uint3jjjS7_jjjS7_jjjj")
    nw = 4 if nc <= 4 else 2
    rows = (nw if small else 1) if nc == 1 else 2
    fu = Fusion(gate=gate.data_ptr() if fused else None, glu_op=2)
    one = U3(1, 0, 1)
    a = [P(x), P(y), ctypes.c_void_p(None), fu, P(dst), I(0), I(K), I(R), U3(0, 0, 0), I(K // 256), I(K // 32), I(R), one, I(0), I(0), I(0), one, I(0), I(0), I(0), I(0)]
    return lambda: launch(f, ((R + rows - 1) // rows, 1, 1), (32, nw, 1), 0, a)


def fast(m, nc, fused, x, gate, y, dst, R, K):
    f = m.fn("tr3_mv1g" if fused else f"tr3_mv{nc}")
    nch = K // 32; nw = (nch + 31) // 32
    a = [P(x), P(gate if fused else None), P(y), P(dst), I(K // 256), I(nch), I(nch), I(R), I(2)]
    return lambda: launch(f, (R // 256, 1, 1), (32, nw, 1), nw * nc * 64 * 4 * (2 if fused else 1), a)


def weights(R, K):  # 適当な中身
    b = torch.randint(0, 256, (R, K // 256 * 66), dtype=torch.uint8, device=DEV)
    b[:, :K // 128] = (torch.rand((R, K // 256), device=DEV) * 1e-3 + 5e-4).to(torch.float16).contiguous().view(torch.uint8).view(R, -1)
    return b


def acts(K, nc):  # block_q8_1: 倍率2つ (16bitの小数) と int8 が32個
    q = torch.randint(-127, 128, (nc * K // 32, 32), dtype=torch.int8, device=DEV)
    d = (torch.rand(len(q), device=DEV) * .02 + .001).to(torch.float16)
    b = torch.cat((torch.stack((d, (d.float() * q.float().sum(1)).to(torch.float16)), 1).view(torch.uint8).view(len(q), 4), q.view(torch.uint8)), 1).contiguous()
    return b, (q.float() * d.float()[:, None]).view(nc, K)


def timing(go, n):
    for _ in range(5):
        go()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n):
        go()
    torch.cuda.synchronize()
    return (time.time() - t) / n * 1e3


def main():
    rest.watch(leave)
    out = {"合っているか": {}, "速さ (ms)": {}}
    new = Mod(LOOP / "tr3-run.cubin")
    org = Mod(LOOP / "iq2-org.cubin") if (LOOP / "iq2-org.cubin").exists() else None
    torch.manual_seed(1)

    def check(name, got, want):
        e = float((got - want).abs().max() / want.abs().max())
        out["合っているか"][name] = e
        print(f"{'○' if e < 1e-3 else '×'} {name}: 一番大きい違い {e:.1e}", flush=True)

    for R, K in ((512, 6656), (512, 4096), (256, 19968), (256, 6656)):
        x, g = weights(R, K), weights(R, K); wx, wg = tr.dense(x, torch.float32), tr.dense(g, torch.float32)
        for nc in range(1, 9):
            y, v = acts(K, nc)
            for fused in ((False, True) if nc == 1 else (False,)):
                want = v @ wx.T
                if fused:
                    want = want * torch.nn.functional.silu(v @ wg.T)
                for nm, mk in (("速い計算", lambda d: fast(new, nc, fused, x, g, y, d, R, K)), ("もとの形の計算", lambda d: slow(new, nc, fused, nc == 1 and K <= 4096, x, g, y, d, R, K))):
                    if nm == "速い計算" and nc > 4 and K > 8192:
                        continue  # スレッドが多すぎてレジスタが足りない。この形は、もとの形の計算を使う
                    d = torch.full((nc, R), float("nan"), device=DEV); mk(d)(); torch.cuda.synchronize()
                    check(f"{nm} {R}×{K} {nc}語{' ゲートつき' if fused else ''}", d, want)
    # 圧縮の計算: GPU で圧縮して戻した値が、もとの重みに近いか
    w = torch.randn((512, 512), device=DEV) * .01
    H = torch.eye(512, device=DEV); b = tr.encode(w, [(0, tr.Fac([tr.ridge(H, .02, .02)]))]); q = tr.dense(b, torch.float32)
    e = float(((q - w) ** 2).sum() / (w ** 2).sum()); out["圧縮の誤差"] = e
    print(f"圧縮の誤差 {e:.4f} (0.075くらいなら正しい)", flush=True)
    t = time.time(); w = torch.randn((19968, 6656), device=DEV) * .01; H = torch.eye(6656, device=DEV); fc = tr.Fac([tr.ridge(H, .02, .02)]); torch.cuda.synchronize(); t1 = time.time()
    tr.encode(w, [(0, fc)]); torch.cuda.synchronize(); out["圧縮1枚の秒"] = time.time() - t1
    print(f"19968×6656 の圧縮 {time.time() - t1:.1f}秒", flush=True); del w, H, fc; torch.cuda.empty_cache()
    for R, K, nm in ((19968, 6656, "ゲート＋up"), (6656, 19968, "down"), (4096, 6656, "注意 q"), (6656, 4096, "注意 出力")):
        x, g = weights(R, K), weights(R, K); fused = nm == "ゲート＋up"
        for nc in ((1, 2, 4, 8) if fused else (1, 4)):
            y, v = acts(K, nc); d = torch.empty((nc, R), device=DEV); fu = fused and nc == 1
            r = {"自作 (速い)": timing(fast(new, nc, fu, x, g, y, d, R, K), 60), "自作 (もとの形)": timing(slow(new, nc, fu, nc == 1 and K <= 4096, x, g, y, d, R, K), 60)}
            if org:
                r["IQ2_XXS"] = timing(slow(org, nc, fu, nc == 1 and K <= 4096, x, g, y, d, R, K), 60)
            mb = R * K / 256 * 66 * (2 if fu else 1) / 1e6
            out["速さ (ms)"][f"{nm} {nc}語"] = r
            print(f"{nm} {nc}語 ({mb:.0f}MB)  " + "  ".join(f"{k} {t:.3f}ms ({mb / t / 1e3 * 1e0:.0f}GB/s)" for k, t in r.items()), flush=True)
    (LOOP / "gputest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
