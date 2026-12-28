#!/usr/bin/env python3
"""計算のしかたの確認: 4層ごとの「広い注意」の層で、位置の回転 (RoPE) をかける・かけないの2通りで、文章の当てやすさ (NLL) を比べる。
llama.cpp の本物の計算は「かけない」。読むだけで、書くのは loop/nll-check.json だけ。"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import glimmer_fix as fx
from glimmer_fix import AT, BF, DATA, DEV, E, FF, G, LAYERS, NORM, OLD, Q8, ROOT, TN, Gguf, decode, ffn, free, lin, rms, rope


def att(x, g, w, on):
    B = x.shape[0]
    R = rope if on else (lambda v: v)
    X = rms(x) * g["attn_norm"]
    q = R(rms(lin(X, w["attn_q"]).view(B, TN, 32, 128).transpose(1, 2)) * g["attn_q_norm"])
    k = R(rms(lin(X, w["attn_k"]).view(B, TN, 2, 128).transpose(1, 2)) * g["attn_k_norm"])
    v = lin(X, w["attn_v"]).view(B, TN, 2, 128).transpose(1, 2)
    o = F.scaled_dot_product_attention(q, k.repeat_interleave(16, 1), v.repeat_interleave(16, 1), is_causal=True)
    o = o.transpose(1, 2).reshape(B, TN, 4096) * torch.sigmoid(lin(X, w["attn_gate"]))
    return x + rms(lin(o, w["attn_output"]), 1e-8) * g["post_attention_norm"]


def main():
    t0 = time.time()
    A, T8 = Gguf(OLD), Gguf(Q8)
    z = np.load(DATA)
    ev, held, keep, evp = (z[k] for k in ("ev", "held", "keep", "evp"))
    ids = np.concatenate([ev, held])
    first = np.concatenate([evp, np.full(len(held), 32)]).clip(1)
    pos = np.full(1 << 18, -1, np.int64); pos[keep] = np.arange(len(keep))
    d, t, _ = A.t["token_embd.weight"]
    uni, inv = np.unique(ids, return_inverse=True)

    def row(i):
        src, k = (A, pos[i]) if d[1] == len(keep) and pos[i] >= 0 else (T8, i)
        d_, t_, _ = src.t["token_embd.weight"]; rb = d_[0] // fx.TYPES[t_][1] * fx.TYPES[t_][2]
        return decode(src.raw("token_embd.weight", int(k) * rb, rb), [d_[0], 1], t_).float()
    e = rms(torch.cat([row(i) for i in uni]))[torch.from_numpy(inv.reshape(-1)).to(DEV)].view(len(ids), TN, E)
    X = {"全部の層で回転": e.to(BF), "4層ごとに回転なし": e.to(BF).clone()}
    for l in range(LAYERS):
        n_ = lambda x: f"blk.{l}.{x}.weight"
        g = {x: decode(A.raw(n_(x)), *A.t[n_(x)][:2]) for x in NORM}
        w = {x: decode(A.raw(n_(x)), *A.t[n_(x)][:2]).to(BF) for x in AT}
        for k, x in X.items():
            on = k.startswith("全部") or l % 4 != 3
            for i in range(0, len(x), 8):
                x[i:i + 8] = att(x[i:i + 8].float(), g, w, on).to(BF)
        del w; free()
        w = {x: decode(A.raw(n_(x)), *A.t[n_(x)][:2]).to(BF) for x in FF}
        for x in X.values():
            for i in range(0, len(x), 4):
                x[i:i + 4] = ffn(x[i:i + 4].float(), g, w).to(BF)
        del w; free()
        if l % 8 == 7 or l == LAYERS - 1:
            print(f"{l + 1}/{LAYERS}層 {time.time() - t0:.0f}秒", flush=True)
    b = np.memmap(G / "fix" / "cache" / "output", np.uint8, "r").reshape(len(keep), -1)
    O = torch.empty((len(keep), E), dtype=BF, device=DEV)
    for i in range(0, len(keep), 8192):
        c = torch.from_numpy(np.array(b[i:i + 8192])).to(DEV).view(-1, E // 32, 34)
        O[i:i + 8192] = (c[:, :, 2:].contiguous().view(torch.int8).float() * c[:, :, :2].contiguous().view(torch.float16).float()).view(-1, E).to(BF)
    on = decode(A.raw("output_norm.weight"), *A.t["output_norm.weight"][:2])
    R = {}
    for k, x in X.items():
        r = []
        for i in range(len(ids)):
            a = int(first[i]); y = torch.from_numpy(pos[ids[i, a:TN]]).to(DEV)
            q = fx.logp(lin(rms(x[i, a - 1:TN - 1]) * on, O)); ok = y >= 0
            r.append([float(-q[ok].gather(1, y[ok][:, None]).mean()), float((q.argmax(-1) == y)[ok].float().mean())])
        R[k] = r
        r = np.array(r)
        print(f"{k}: NLL 質問への答え9本 {r[:len(ev), 0].mean():.4f} / ほか{len(held)}本 {r[len(ev):, 0].mean():.4f}   次の単語が当たる割合 {100 * r[:, 1].mean():.1f}%", flush=True)
    (ROOT / "loop" / "nll-check.json").write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
