#!/usr/bin/env python3
"""CPU の計算だけを、記録した入力で再生して、速さと答えを比べる (muse-replay.exe)。
TR_RUNS: 「CPUのdll:層の間の休み(us):1語ごとの休み(us):くり返し:温めるか:環境変数=値,…」を空白で区切って並べる。答えは loop/replay-ref.bin と比べる (なければ書く)"""
import os, shutil, socket, subprocess, sys, time
import glimmer_loop as L
from glimmer_core import say

env = os.environ.get


def wait():
    told = False
    while True:
        with socket.socket() as k:
            k.settimeout(1)
            if k.connect_ex(("127.0.0.1", 8080)):
                break
        if not told:
            say("会話用の Glimmer が開いています。閉じると測定を始めます"); told = True
        if L.rest.stopped():
            sys.exit(3)
        time.sleep(5)


def main():
    if env("TR_STAGE", "") == "kld":
        return kld()
    wait()
    L.setup_tr("select-12.dll", "cudart-tr1.dll")
    exe = L.TR / "muse-replay.exe"
    shutil.copy2(L.safe("muse-replay.exe"), exe)
    model = next(L.G.glob(f"Muse-Glimmer-1.5-30B-TR-{env('TR_BASE', 'V141').split('+')[0]}.gguf"))
    for r in env("TR_RUNS", "select-12.dll:400:34000:1:0:").split():
        dll, gap, idle, rep, warm, ex = (r.split(":", 5) + [""] * 6)[:6]
        d = L.TR / "replay-cpu.dll"
        shutil.copy2(L.safe(dll), d)
        e = {**os.environ, "GGML_CPU_TILED_MM": "0", "MUSE_FFN": str(L.LOOP / "est-e7"), "MUSE_FFN_KEEP": "4g1.0cr", "MUSE_OUT": str(L.LOOP / "out3b.bin"), "MUSE_FFN_LOG": str(L.LOOP / "ffn.log")}
        for kv in ex.split(",") if ex else []:
            k, v = kv.split("=", 1); e[k] = v.replace("+", ",")
        q = subprocess.run([str(exe), str(model), str(L.LOOP / env("TR_DUMP", "dump.bin")), str(d), gap, idle, rep, str(L.LOOP / env("TR_REF", "replay-ref.bin")), warm or "0"],
                           cwd=L.TR, env=e, capture_output=True, text=True, encoding="utf-8", errors="replace")
        say(f"[{r}]\n    " + "\n    ".join((q.stdout + ("" if q.returncode == 0 else f"\n終わり方 {q.returncode}\n" + q.stderr[-600:])).strip().splitlines()))
        f = L.LOOP / "ffn.log"
        if f.exists():
            say("    " + f.read_text(encoding="utf-8", errors="replace").strip()[:330])
            try:
                f.unlink()
            except OSError:
                pass


def kld():
    """同じ文章を1語ずつ読ませて、設定を変えたときの答えの確率のずれを測る (muse-kld.exe)。TR_RUNS: 「CPUのdll:環境変数=値,…」。1つ目を基準にする"""
    import numpy as np
    wait()
    L.setup_tr("select-12.dll", "cudart-tr1.dll")
    exe = L.TR / "muse-kld.exe"
    shutil.copy2(L.safe("muse-kld.exe"), exe)
    model = next(L.G.glob(f"Muse-Glimmer-1.5-30B-TR-{env('TR_BASE', 'V141').split('+')[0]}.gguf"))
    ref = None
    if env("TR_REF", ""):  # 前に記録した基準を使う
        ref = np.fromfile(L.safe(env("TR_REF", "")), np.float32).reshape(-1, 64, 2)
    for i, r in enumerate(env("TR_RUNS", "").split()):
        dll, _, ex = r.partition(":")
        L.swap(L.safe(dll), L.TR / "ggml-cpu-alderlake.dll")
        e = {**os.environ, "GGML_CPU_TILED_MM": "0", "MUSE_FFN": str(L.LOOP / "est-e7"), "MUSE_FFN_KEEP": "4g1.0cr", "MUSE_OUT": str(L.LOOP / "out3b.bin"), "MUSE_TR": str(L.LOOP / "tr3-run.cubin")}
        for kv in ex.split(",") if ex else []:
            k, v = kv.split("=", 1); e[k] = v.replace("+", ",")
        out = L.LOOP / f"kld-{env('TR_OUT', '')}{i}.bin"
        q = subprocess.run([str(exe), str(model), str(L.LOOP / "kld-text.bin"), str(out)], cwd=L.TR, env=e, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if q.returncode:
            say(f"[{r}] 失敗 {q.returncode} {(q.stdout + q.stderr)[-800:]}"); continue
        a = np.fromfile(out, np.float32).reshape(-1, 64, 2)
        last = q.stdout.strip().splitlines()[-1]
        if ref is None:
            ref = a; say(f"[{r}] 基準 {len(a)}語  {last}"); continue
        kl = np.zeros(len(a))
        for t in range(len(a)):
            d = dict(zip(a[t, :, 0].astype(int), a[t, :, 1]))
            lo = a[t, -1, 1]
            p = ref[t, :, 1]; qv = np.array([d.get(int(k), lo) for k in ref[t, :, 0]])
            kl[t] = float((p * np.log(np.maximum(p, 1e-12) / np.maximum(qv, 1e-12))).sum() - p.sum() + qv.sum())
        say(f"[{r}] ずれ {kl.mean():.5f} (中央 {np.median(kl):.5f})、1位が同じ {100 * (a[:, 0, 0] == ref[:, 0, 0]).mean():.2f}%  {last}")
    L.swap(L.safe("select-12.dll"), L.TR / "ggml-cpu-alderlake.dll")


if __name__ == "__main__":
    main()
