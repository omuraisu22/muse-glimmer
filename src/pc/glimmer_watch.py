#!/usr/bin/env python3
"""測定中のGPUの様子 (クロック、電力、メモリ、速さをおさえている理由) を、裏で3分だけ1秒ごとに記録する。見るだけで、設定は変えない。
TR_MODE=watch で呼ぶと、記録係を裏で動かしてすぐに終わる。記録は loop/watch.json。"""
import ctypes, json, os, subprocess, sys, time
from pathlib import Path

OUT = Path(__file__).resolve().parent / "loop" / "watch.json"
Q = "clocks.sm,clocks.mem,power.draw,enforced.power.limit,memory.used,utilization.gpu,temperature.gpu,pstate,clocks_event_reasons.active,pcie.link.gen.current,pcie.link.width.current"


def run(*a):
    return subprocess.run(a, capture_output=True, text=True, errors="replace", creationflags=0x08000000).stdout.strip()


def record():
    class S(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_byte), ("flag", ctypes.c_byte), ("pct", ctypes.c_byte), ("r", ctypes.c_byte), ("a", ctypes.c_ulong), ("b", ctypes.c_ulong)]
    s = S(); ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
    d = {"電源につながっているか": s.ac, "電池": s.pct, "電源プラン": run("powercfg", "/getactivescheme"), "GPUを使っているもの": run("nvidia-smi")[-1800:], "項目": Q, "値": []}
    end = time.time() + float(os.environ.get("TR_SEC", "180"))
    while time.time() < end:
        d["値"].append(time.strftime("%H:%M:%S ") + run("nvidia-smi", f"--query-gpu={Q}", "--format=csv,noheader,nounits"))
        t = OUT.with_suffix(".part"); t.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        try:
            os.replace(t, OUT)
        except OSError:
            pass
        time.sleep(1)


def main():
    subprocess.Popen([sys.executable, __file__, "record"], creationflags=0x00000008 | 0x08000000, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    print("記録を始めました (3分で自動で終わります)")


if __name__ == "__main__":
    record()
