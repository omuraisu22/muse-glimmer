#!/usr/bin/env python3
"""CPU の計算だけを、記録した入力で再生して、速さと答えを比べる (muse-replay.exe)。
TR_RUNS: 「CPUのdll:層の間の休み(us):1語ごとの休み(us):くり返し:温めるか:環境変数=値,…」を空白で区切って並べる。答えは loop/replay-ref.bin と比べる (なければ書く)"""
import os, shutil, socket, subprocess, sys, time
import glimmer_loop as L
from glimmer_core import say

env = os.environ.get


def main():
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


if __name__ == "__main__":
    main()
