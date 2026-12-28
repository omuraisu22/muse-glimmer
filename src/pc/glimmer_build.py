#!/usr/bin/env python3
"""直し方くらべ (glimmer_fix.py) の結果から、実際に動かせるモデルを1つ組み立てる。
使い方: glimmer_build.py 指示.json   指示の例: {"name": "V121", "pick": true, "graft": [41, 42], "scale": "1組ずつ選ぶ＋倍率の学習"}
"auto": true なら、採点用の文章 (直すのにも選ぶのにも使っていない26本) で一番良かった直し方で作る。今の版より2%以上良いときだけ。
今のモデル (V110) は読むだけ。新しいファイルを1つ作り、書いた中身を読み直して確かめる。
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import glimmer_fix as fx

# 256個ごとの塊の中で、倍率 (16bit小数) が入っている場所
SCALE_AT = {19: [0], 16: [0], 17: [0], 22: [0], 18: [0], 21: [0], 23: [0], 12: [0, 2], 10: [80, 82], 11: [108]}


def fold(b, t, R, s):
    """重みの倍率を、量子化された中身に直接かけこむ。s は行ごと、または (行, 256個ごと)"""
    by = fx.TYPES[t][2]
    a = b.reshape(R, -1, by).copy()
    s = np.asarray(s, np.float32)
    s = np.broadcast_to(s[:, None] if s.ndim == 1 else s, a.shape[:2])
    if t == 29:  # iq1_m は倍率が4つに分かれて入っている
        c = a[:, :, 48:56].copy().view(np.uint16)
        u = (c[..., 0] >> 12) | ((c[..., 1] >> 8) & 0xF0) | ((c[..., 2] >> 4) & 0xF00) | (c[..., 3] & 0xF000)
        v = (u.astype(np.uint16).view(np.float16).astype(np.float32) * s).astype(np.float16).view(np.uint16)
        c &= 0x0FFF
        c[..., 0] |= (v & 0xF) << 12; c[..., 1] |= (v & 0xF0) << 8; c[..., 2] |= (v & 0xF00) << 4; c[..., 3] |= v & 0xF000
        a[:, :, 48:56] = c.view(np.uint8)
    else:
        for o in SCALE_AT[t]:
            h = a[:, :, o:o + 2].copy().view(np.float16)[..., 0].astype(np.float32) * s
            a[:, :, o:o + 2] = h.astype(np.float16)[..., None].view(np.uint8)
    return a.reshape(-1)


def layout(path):
    """GGUF の先頭: 設定の部分はそのまま使い、重みの一覧だけ読む"""
    import struct
    g = fx.Gguf(path)
    b = open(path, "rb").read(48 << 20)
    names = list(g.t)
    info = b.index(struct.pack("<Q", len(names[0].encode())) + names[0].encode())
    return g, b[:info], names


def choose():
    R = json.loads(fx.RES.read_text(encoding="utf-8"))
    b = R["今の20 tok/s版"]
    v = {k: sum(R[k][x][0] / b[x][0] for x in ("日本語", "英語・コード")) / 2 for k in R}  # 日本語と英語・コードを同じ重さで
    tag = min(v, key=v.get)
    gain = 100 * (1 - v[tag])
    if gain < 2:
        sys.exit(f"2%以上良くなった直し方がなかったので、作りませんでした (一番良かったもの: {tag} {gain:.1f}%)")
    print(f"一番良かった直し方: {tag} (ずれ {gain:.1f}%減)", flush=True)
    j = {}
    if tag.startswith("3bit移植"):
        j["graft"] = list(range(fx.L0, min(fx.L0 + 7, fx.LAYERS)))
    elif tag.startswith("選び直し ") and tag != "選び直し 1組ずつ選ぶ":
        j["mix"] = tag.split(" ", 1)[1]
    elif "1組ずつ選ぶ" in tag:
        j["pick"] = True
    if "倍率の学習" in tag:
        j["scale"] = tag
    return j


def build(j):
    import struct
    if j.get("auto"):
        j = {**j, **choose()}
    A, head, names = layout(fx.OLD)
    out = fx.G / f"Muse-Glimmer-1.5-30B-{j['name']}.gguf"
    L = range(fx.L0, fx.LAYERS)
    new, what = {}, []
    if j.get("graft"):
        g = fx.Gguf(fx.IQ3)
        for l in j["graft"]:
            for x in ("ffn_gate", "ffn_up"):
                nm = f"blk.{l}.{x}.weight"
                if g.size(nm) > A.size(nm):
                    new[nm] = (g.t[nm][1], g.raw(nm))
        what.append(f"3bit移植 {len(new)}個")
    mix = {}
    if j.get("mix"):
        mix = {(l, x): j["mix"] for l in L for x in fx.AT + fx.FF}
    if j.get("pick"):
        plan = json.loads((fx.OUT / "pick.json").read_text(encoding="utf-8"))
        mix = {(l, x): plan.get(f"{l}{'注意' if x in fx.AT else 'FFN'}", "") for l in L for x in fx.AT + fx.FF}
    n = 0
    for (l, x), m in mix.items():
        nm = f"blk.{l}.{x}.weight"
        f = fx.OUT / m / nm if m else None
        if f and f.exists() and nm not in new:
            new[nm] = (A.t[nm][1], np.fromfile(f, np.uint8)); n += 1
    if n:
        what.append(f"選び直し {n}個")
    if j.get("scale"):
        P = torch.load(fx.OUT / (j["scale"] + ".pt"), map_location="cpu")["best"]
        ex = lambda t: np.exp(t.float().cpu().numpy())
        for l in L:
            for x in fx.NORM:
                nm = f"blk.{l}.{x}.weight"
                new[nm] = (0, (A.raw(nm).view(np.float32) * ex(P[l][x])).astype(np.float32).view(np.uint8))
            for x in fx.AT + fx.FF:
                nm = f"blk.{l}.{x}.weight"
                t, b = new.get(nm, (A.t[nm][1], None))
                b = A.raw(nm) if b is None else b
                s = ex(P[l]["s_" + x])
                if "d_" + x in P[l]:
                    s = s[:, None] * ex(P[l]["d_" + x])
                new[nm] = (t, fold(b, t, A.t[nm][0][1], s))
        nm = "output_norm.weight"
        new[nm] = (0, (A.raw(nm).view(np.float32) * ex(P["on"]["on"])).astype(np.float32).view(np.uint8))
        what.append("倍率の学習")
    # 重みの一覧を作り直す (大きさが変わったぶん、場所をずらす)
    size = lambda nm: len(new[nm][1]) if nm in new else A.size(nm)
    info, at, off = b"", {}, 0
    for nm in names:
        d, t, _ = A.t[nm]
        t = new[nm][0] if nm in new else t
        at[nm] = off
        info += struct.pack("<Q", len(nm.encode())) + nm.encode() + struct.pack("<I", len(d)) + struct.pack(f"<{len(d)}Q", *d) + struct.pack("<IQ", t, off)
        off += (size(nm) + 31) // 32 * 32
    base = (len(head) + len(info) + 31) // 32 * 32
    tmp = str(out) + ".part"
    sparse = os.environ.get("BUILD_SPARSE")  # 動作確認用: 変えたところだけ書く
    with open(tmp, "wb") as o:
        o.write(head + info)
        o.truncate(base + off)
        for k, nm in enumerate(names):
            if nm in new or not sparse:
                o.seek(base + at[nm])
                o.write((new[nm][1] if nm in new else A.raw(nm)).tobytes())
            if k % 100 == 99:
                print(f"  {k + 1}/{len(names)}", flush=True)
    B = fx.Gguf(tmp)  # 読み直して確かめる
    assert list(B.t) == names and all(B.size(nm) == size(nm) for nm in names)
    for nm in new:
        assert (B.raw(nm) == new[nm][1]).all(), nm
    B.f.close()
    os.replace(tmp, out)
    print(f"できました: {out.name}  {(base + off) / 1e9:.2f}GB ({'、'.join(what) or '変更なし'})", flush=True)
    return new


if __name__ == "__main__":
    t0 = time.time()
    build(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    print(f"{time.time() - t0:.0f}秒", flush=True)
