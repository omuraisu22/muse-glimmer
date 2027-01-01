#!/usr/bin/env python3
"""Ora 1.9bpw (EXL3 のトレリス、safetensors) を読んで、ふつうの重みに戻す。glimmer_core.Gguf と同じ呼び方で使える。
形式: 16x16個の枠ごとに 16*bit 個の uint16。重み1個につき、並びの 16bit 分を番号にして、mul1 の式で値を決める。
そのあと、128個ずつのアダマール変換を入力と出力の両方にかけ、su (入力) と sv (出力) をかける。
参考にしたコード: ora-vllm (Apache 2.0) の formats/exl3.py、ExLlamaV3 (MIT)"""
import json, math, struct
import numpy as np
import torch

NAMES = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_gate": "self_attn.gate_proj", "attn_output": "self_attn.o_proj",
         "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
         "attn_norm": "input_layernorm", "post_attention_norm": "post_attention_layernorm", "ffn_norm": "pre_feedforward_layernorm", "post_ffw_norm": "post_feedforward_layernorm"}
P = "model.language_model."
DT = {"I32": np.int32, "F16": np.float16, "U8": np.uint8, "BF16": np.uint16}


def lut(dev):
    """16bit の番号 → 値 (mul1)"""
    x = (np.arange(65536, dtype=np.uint64) * 0x83DCD12D) & 0xFFFFFFFF
    s = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24)
    f = lambda b: np.asarray(b).astype(np.uint16).view(np.float16).astype(np.float64)
    return torch.from_numpy((f(s + 0x6400) * f([0x1EEE]) + f([0xC931])).astype(np.float16)).to(dev)


def hadamard(dev):
    h = torch.ones(1, 1)
    while len(h) < 128:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    return (h / math.sqrt(128)).to(dev)


def layout():
    """枠の中で、i 番目の重みが入る場所 (行*16+列)"""
    o = np.empty(256, np.int64)
    for lane in range(32):
        for t in range(4):
            for z in range(2):
                o[2 * (4 * lane + t) + z] = (lane // 4 + 8 * (t // 2)) * 16 + 2 * (lane % 4) + 8 * (t % 2) + z
    return o


def trellis(w, N, K, dev, tab, H):
    """I32 の並び → 回転を戻した重み (N x K)。su と sv はまだかけていない"""
    W = w.size * 2 * 256 // (N * K)          # 1枠の uint16 の数
    k2 = W // 8                               # bit の2倍
    ka = k2 // 2
    wd = np.full(256, ka) + (np.arange(256) % 2 if k2 % 2 else 0)
    st = np.cumsum(wd) - ka                   # 番号の先頭の場所 (並びは 16-ka だけ右に回してある)
    st = torch.from_numpy(st % (W * 16)).to(dev)
    j, off = st // 16, st % 16
    inv = torch.from_numpy(np.argsort(layout())).to(dev)
    u = torch.from_numpy(w.reshape(K // 16, -1).view(np.int16).copy()).view(K // 16, N // 16, W)
    out = torch.empty((N, K), dtype=torch.float16 if dev.type == "cuda" else torch.float32, device=dev)
    for a in range(0, K // 16, 32):           # 入力 512個ずつ
        b = u[a:a + 32].to(dev).to(torch.int32) & 0xFFFF
        s = ((((b[..., j].to(torch.int64) << 16) | b[..., (j + 1) % W]) >> (16 - off)) & 0xFFFF)
        v = tab[s[..., inv]].float()          # (列の枠, 行の枠, 256)
        n = v.shape[0]
        v = v.view(n, N // 16, 16, 16).permute(1, 2, 0, 3).reshape(N, n * 16)
        v = (v.view(N, -1, 128) @ H).view(N // 128, 128, -1)
        out[:, a * 16:(a + n) * 16] = (H @ v).reshape(N, -1).to(out.dtype)
        del b, s, v
    return out


class Ora:
    def __init__(self, folder, other, dev, decode):
        """folder: safetensors の置き場所、other: 足りない倍率 (q と k の正規化) を借りる Gguf"""
        self.path, self.dir, self.o, self.dev, self.decode = folder, folder, other, dev, decode
        self.h = {}
        for f in sorted(folder.glob("model-*.safetensors")):
            with open(f, "rb") as g:
                n = struct.unpack("<Q", g.read(8))[0]
                for k, v in json.loads(g.read(n)).items():
                    if k != "__metadata__":
                        self.h[k] = (f, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["dtype"], v["shape"])
        self.tab, self.H = lut(dev), hadamard(dev)
        V = self.h[P + "embed_tokens.weight"][4][0]
        self.t = {"token_embd.weight": ([6656, V], 16, 0)}

    def size_all(self):
        return sum(v[2] for v in self.h.values())

    def get(self, k, at=0, n=None):
        f, a, s, d, _ = self.h[k]
        n = s if n is None else n
        b = np.empty(n, np.uint8); m = memoryview(b); g = 0
        with open(f, "rb", buffering=0) as q:
            q.seek(a + at)
            while g < n:
                r = q.readinto(m[g:g + (64 << 20)])
                if not r:
                    raise EOFError(k)
                g += r
        return b.view(DT[d])

    def vec(self, k):
        x = self.get(k)
        if self.h[k][3] == "BF16":
            return torch.from_numpy(x.astype(np.int16, casting="unsafe").copy()).view(torch.bfloat16).float().to(self.dev)
        return torch.from_numpy(x.astype(np.float32)).to(self.dev)

    def mat(self, k):  # k: 名前 (.weight の前まで)
        su, sv = self.vec(k + ".qtip_su"), self.vec(k + ".qtip_sv")
        w = trellis(self.get(k + ".weight"), sv.numel(), su.numel(), self.dev, self.tab, self.H)
        o = torch.empty(w.shape, dtype=torch.bfloat16, device=self.dev)
        for i in range(0, len(w), 2048):
            o[i:i + 2048] = (w[i:i + 2048].float() * sv[i:i + 2048, None] * su).to(torch.bfloat16)
        return o

    def w(self, nm):
        if nm == "output_norm.weight":
            return self.vec(P + "norm.weight")
        _, l, x, _ = nm.split(".")
        k = f"{P}layers.{l}.{NAMES.get(x, x)}"
        if k + ".qtip_su" in self.h:
            w = self.mat(k)
            if x in ("attn_q", "attn_k"):  # GGUF は、位置の回転の組が隣どうしになるように行を並べかえている
                w = w.view(-1, 2, 64, w.shape[1]).transpose(1, 2).reshape(w.shape)
            return w
        if k + ".weight" in self.h:
            return self.vec(k + ".weight") + 1  # 層の倍率は「1 からの差」で入っている (GGUF は 1 を足したもの)
        return self.o.w(nm)

    def rows(self, nm, idx):
        su = self.vec(P + "embed_tokens.had128_su")
        b = np.concatenate([self.get(P + "embed_tokens.weight", int(i) * 1716, 1716) for i in idx])
        x = self.decode(b, [6656, len(idx)], 16).float()
        return (x.view(len(idx), -1, 128) @ self.H).view(len(idx), -1) * su
