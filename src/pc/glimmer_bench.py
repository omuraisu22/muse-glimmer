#!/usr/bin/env python3
"""CPU の計算だけを、記録した入力で再生して、速さと答えを比べる (muse-replay.exe)。
TR_RUNS: 「CPUのdll:層の間の休み(us):1語ごとの休み(us):くり返し:温めるか:環境変数=値,…」を空白で区切って並べる。答えは loop/replay-ref.bin と比べる (なければ書く)"""
import os, shutil, socket, subprocess, sys, time
from pathlib import Path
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
    if env("TR_STAGE", "") == "bat":
        return bat()
    if env("TR_STAGE", "") == "aime":
        return aime()
    if env("TR_STAGE", "") == "llama-r":
        return llama_r()
    if env("TR_STAGE", "") == "folder":
        return folder()
    if env("TR_STAGE", "") == "real":
        return real()
    if env("TR_STAGE", "") == "finebench":  # 「清書」の CPU の計算だけの速さ (src/fine/bench.c)
        import re; wait(); f = env("TR_FILE", "muse-fine-FQ2.bin"); assert re.fullmatch(r"muse-fine-\w+\.bin", f); x = env("TR_EXE", "muse-finebench.exe"); assert re.fullmatch(r"muse-finebench\w*\.exe", x)
        for k in env("TR_K", "3300").split(","):
            q = subprocess.run([str(L.safe(x)), str(L.G / "llama-r" / f), str(int(k)), str(int(env("TR_REP", "400")))], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=150); say(f"{x} {q.returncode}\n" + q.stdout + q.stderr[-500:])
        return
    if env("TR_STAGE", "") == "partbench":  # 「分け合い」の CPU の計算だけの速さ (src/part/bench.c)
        wait(); q = subprocess.run([str(L.safe("muse-partbench.exe")), str(int(env("TR_REP", "600")))], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120); say(f"partbench {q.returncode}\n" + q.stdout + q.stderr[-500:])
        return
    if env("TR_STAGE", "") == "mm":
        return mm()
    if env("TR_STAGE", "") == "hyb":  # GPU と CPU に同時に計算させるときの、受け渡しの遅れ (src/gpu/hyb/hybtest.c)
        wait()
        for n in env("TR_THREADS", "14").split(","):
            q = subprocess.run([str(L.safe("hybtest.exe")), str(L.safe("hyb.cubin")), str(int(n))], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1200); say(q.stdout.strip() + ("" if q.returncode == 0 else f" 失敗 {q.returncode} {q.stderr[-400:]}"))
        return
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
        q = subprocess.run([str(exe), str(model), str(L.LOOP / "kld-text.bin"), str(out)], cwd=L.TR, env=e, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1200)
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


def real():
    """起動ファイル (TR_BAT) と同じ設定で、同じ文章を1語ずつ読ませて、上位64個の確率を loop/kld-<TR_OUT>.bin に記録する (muse-kld.exe)。glimmer_same.py で、PyTorch の計算や元のモデルとくらべる"""
    import re
    wait(); name = env("TR_BAT", "")
    if not re.fullmatch(r"Glimmer-[\w-]+\.bat", name):
        raise ValueError("使えない名前")
    e, cmd = read_bat(name); srv = Path(cmd.split()[0]); e["NCFFN"] = re.search(r"-ncffn (\d+)", cmd)[1]; m = re.search(r" -m (\S+)", cmd)[1]; exe = srv.parent / "muse-kld2.exe"
    if not exe.exists():
        shutil.copy2(L.safe("muse-kld2.exe"), exe)
    if env("TR_KCH", ""):  # 1,2,8,64 なら、その語数ずつまとめて読ませて、全部の語の確率を kld-<TR_OUT>.bin.c<語数> に書く
        e["KCH"] = env("TR_KCH", "")
    for kv in env("TR_ENV", "").split(",") if env("TR_ENV", "") else []:  # MUSE_ で始まる設定だけを足す
        k, v = kv.split("=", 1); assert k.startswith("MUSE_"); e[k] = v
    for k in env("TR_UNSET", "").split(",") if env("TR_UNSET", "") else []:  # 調べもの用: 起動ファイルの設定を外す
        assert k.startswith("MUSE_"); e.pop(k, None)
    if env("TR_DLL", ""):  # GPU の計算をはさむ DLL だけを、ためしに取りかえる (あとで戻す)
        keep = (srv.parent / "cudart64_12.dll").read_bytes(); L.swap(L.safe(env("TR_DLL", "")), srv.parent / "cudart64_12.dll")
    q = subprocess.run([str(exe), m, str(L.safe(env("TR_TEXT", "kld-text.bin"))), str(L.safe(f"kld-{env('TR_OUT', 'real')}.bin"))], cwd=srv.parent, env=e, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1200)
    if env("TR_DLL", ""):
        (srv.parent / "old.part").write_bytes(keep); os.replace(srv.parent / "old.part", srv.parent / "cudart64_12.dll")
    say(f"{name} {env('TR_ENV', '')}: " + (q.stdout.strip().splitlines() or ["?"])[-1] + ("" if q.returncode == 0 else f" 失敗 {q.returncode} {q.stderr[-800:]}"))


def mm():
    """重み1枚ずつの掛け算が、まとめて計算 (N語) でも1語ずつと同じ答えになるか (muse-mm.exe、src/server/mmtest.cpp)。起動ファイル (TR_BAT) と同じ設定・同じ DLL を通す"""
    import re
    wait(); name = env("TR_BAT", ""); ls = env("TR_LAYERS", "0,20")
    if not re.fullmatch(r"Glimmer-[\w-]+\.bat", name) or not re.fullmatch(r"[\d,]+", ls):
        raise ValueError("使えない名前")
    e, cmd = read_bat(name); d = Path(cmd.split()[0]).parent; m = re.search(r" -m (\S+)", cmd)[1]; exe = d / "muse-mm.exe"; shutil.copy2(L.safe("muse-mm.exe"), exe)
    for kv in env("TR_ENV", "").split(",") if env("TR_ENV", "") else []:
        k, v = kv.split("=", 1); assert k.startswith("MUSE_"); e[k] = v
    q = subprocess.run([str(exe), m, ls], cwd=d, env=e, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1200)
    say(f"{name} {env('TR_ENV', '')} 1語ずつとまとめての違い:\n" + q.stdout + ("" if q.returncode == 0 else f" 失敗 {q.returncode} {q.stderr[-800:]}"))


def llama_r():
    """作り直した重み (回転つき・1.5bit・2枚重ね) を動かすフォルダ glimmer/llama-r を用意する。llama-tr と同じファイルを、容量を増やさずに置く。すでにあるもの (GPU と CPU の計算) は変えない"""
    r = L.G / "llama-r"; r.mkdir(exist_ok=True)
    n = [f.name for f in L.TR.iterdir() if f.is_file() and f.suffix in (".dll", ".exe") and not (r / f.name).exists() and not f.name.startswith(("muse-cpu", "replay"))]
    for x in n:
        L.link(L.TR / x, r / x)
    say(f"llama-r: {len(n)}個を置きました。" + " ".join(f"{x.name}:{x.stat().st_size}{'' if x.stat().st_nlink > 1 else '(写し)'}" for x in sorted(r.iterdir())))


def folder():
    """ためし用のフォルダ glimmer/<TR_DIR> を、llama-r と同じファイル (容量は増えない) で用意して、TR_SWAP (loop のファイル:置く名前,…) だけを取りかえる"""
    import re
    d = env("TR_DIR", "llama-f")
    if not re.fullmatch(r"llama-f\w*", d):
        raise ValueError("使えない名前")
    t = L.G / d; t.mkdir(exist_ok=True)
    for f in (L.G / "llama-r").iterdir():
        if f.is_file() and f.suffix in (".dll", ".exe", ".fix", ".cubin"):
            L.link(f, t / f.name)
    for kv in env("TR_SWAP", "").split(",") if env("TR_SWAP", "") else []:
        a, b = kv.split(":"); assert re.fullmatch(r"[\w.-]+\.(dll|exe|cubin)", b), b; L.swap(L.safe(a), t / b)
    say(f"{d}: {len(list(t.iterdir()))}個 {env('TR_SWAP', '')}")


def read_bat(name):
    """起動ファイルから、環境変数と llama-server の命令を読む"""
    import re
    e, cmd = dict(os.environ), None
    full = lambda x: re.sub(r"%(\w+)%", lambda m: e.get(m[1], ""), x)
    for x in (L.LOOP.parent / name).read_text(encoding="ascii").splitlines():
        x = full(x.strip())
        if x.lower().startswith("set ") and "=" in x:
            k, v = x[4:].split("=", 1); e[k] = v
        elif x.lower().startswith("copy /y "):
            _, _, a, b = x.split()[:4]; shutil.copy2(a, b)
        elif "muse-server" in x and " -m " in x:
            cmd = x
    return e, cmd


def aime():
    """起動ファイル (TR_BAT) のモデルに、AIME 2026 の30問を解かせる。1問ごとに loop/TR_OUT へ記録し、途中で止まっても続きから始める。
    会話の長さは TR_CTX、CPU で計算する層は TR_NCF、考える強さは TR_EFFORT"""
    import json, re, urllib.request
    wait()
    name = env("TR_BAT", "")
    if not re.fullmatch(r"Glimmer-[\w-]+\.bat", name):
        raise ValueError("使えない名前")
    e, cmd = read_bat(name)
    ctx, lim, eff = int(env("TR_CTX", "32768")), int(env("TR_MAX", "30000")), env("TR_EFFORT", "xhigh")
    out, log = L.safe(env("TR_OUT", "aime-v141.jsonl")), L.LOOP / "aime-server.log"
    for x, y in ((r"--log-file \S+", f"--log-file {log}"), (r"--port 8080", "--port 8081"), (r"-c \d+", f"-c {ctx}"), (r"-ncffn \d+", f"-ncffn {int(env('TR_NCF', '12'))}")):
        cmd, n = re.subn(x, lambda _: y, cmd)
        assert n == 1, x
    Q = [json.loads(x) for x in L.safe("aime2026.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    done = {json.loads(x)["i"]: json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()} if out.exists() else {}
    todo = range(len(Q))
    if env("TR_AGAIN", ""):  # 前の結果のうち、長すぎて途中で終わった問題だけを解き直す
        todo = [d["i"] for d in map(json.loads, L.safe(env("TR_AGAIN", "")).read_text(encoding="utf-8").splitlines()) if d["end"] == "length"]
    if env("TR_KV", ""):  # 会話の記録の細かさ
        kv = {"4": "q4_0", "8": "q8_0"}[env("TR_KV", "")]
        cmd = re.sub(r"(-ct[kv]) \S+", lambda m: f"{m[1]} {kv}", cmd)
    if len(done) < len(todo):
        p = subprocess.Popen(cmd, env=e, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        def act(why):  # ゲームが始まったか、止める合図。サーバーを止めて、あとで続きから
            p.kill(); print("    休みます" if why != "stop" else "    止めます", flush=True); os._exit(3 if why == "stop" else 4)
        L.rest.watch(act)
        u = "http://127.0.0.1:8081"
        try:
            t = time.time()
            while True:
                if p.poll() is not None or time.time() - t > 300:
                    raise RuntimeError(f"起動できません {p.returncode}")
                try:
                    if urllib.request.urlopen(u + "/health", timeout=2).status == 200:
                        break
                except OSError:
                    pass
                time.sleep(1)
            for i, q in enumerate(Q):
                if i in done or i not in todo:
                    continue
                b = json.dumps({"messages": [{"role": "user", "content": q["problem"] + "\n\nSolve this problem. The answer is an integer from 0 to 999. Put your final answer within \\boxed{}."}],
                                "max_tokens": lim, "seed": 1, "cache_prompt": False, "chat_template_kwargs": {"reasoning_strength": eff, "reasoning_effort": eff}}).encode()
                r = json.load(urllib.request.urlopen(urllib.request.Request(u + "/v1/chat/completions", b, {"Content-Type": "application/json"}), timeout=7200))
                c, k = r["choices"][0], r["timings"]
                say_ = c["message"].get("content") or ""
                g = re.findall(r"\\boxed\{[^0-9{}]*0*([0-9]+)[^0-9{}]*\}", say_)
                d = {"i": i, "ok": bool(g) and int(g[-1]) == int(q["answer"]), "got": g[-1] if g else None, "answer": int(q["answer"]), "end": c["finish_reason"], "n": k["predicted_n"],
                     "tps": k["predicted_per_second"], "think": c["message"].get("reasoning_content") or "", "say": say_}
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
                done[i] = d
                say(f"AIME {i + 1}/{len(Q)}: {'正解' if d['ok'] else '不正解'}{'（長すぎて途中で終わり）' if d['end'] == 'length' else ''} {d['n']}語 {d['tps']:.1f} tok/s  ここまで {sum(x['ok'] for x in done.values())}/{len(done)}")
        finally:
            p.kill(); p.wait()
    say(f"AIME 2026: {sum(x['ok'] for x in done.values())}/{len(todo)} 正解、途中で終わり {sum(x['end'] == 'length' for x in done.values())}")


def mem():
    """Windows の、空いているメモリと全部のメモリ (GB)"""
    import ctypes

    class M(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(x, ctypes.c_ulonglong) for x in ("tot", "avail", "tpf", "apf", "tv", "av", "ev")]
    m = M(); m.n = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.avail / 2**30, m.tot / 2**30


class Clock:
    """測定中の CPU のクロック (Windows の % Processor Performance、0.5秒ごと)。P コア (0〜11) と E コア (12〜19) に分けて、ふだんの速さに対する割合の平均を出す"""

    def __init__(self):
        import ctypes, threading
        P, D = ctypes.c_void_p, ctypes.c_ulong; d = self.d = ctypes.windll.pdh; d.PdhAddEnglishCounterW.argtypes = [P, ctypes.c_wchar_p, P, ctypes.POINTER(P)]; d.PdhCollectQueryData.argtypes = [P]; d.PdhGetFormattedCounterValue.argtypes = [P, D, P, P]; d.PdhOpenQueryW.argtypes = [P, P, ctypes.POINTER(P)]
        self.q, self.c, self.v, self.on, self.C = P(), [], [], True, ctypes; d.PdhOpenQueryW(None, None, ctypes.byref(self.q))
        for i in range(os.cpu_count() or 1):
            h = P()
            if d.PdhAddEnglishCounterW(self.q, f"\\Processor Information(0,{i})\\% Processor Performance", None, ctypes.byref(h)) == 0:
                self.c.append(h)
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        C = self.C

        class V(C.Structure):
            _fields_ = [("s", C.c_ulong), ("no", C.c_ulong), ("x", C.c_double)]
        self.d.PdhCollectQueryData(self.q)
        while self.on:
            time.sleep(.5); self.d.PdhCollectQueryData(self.q); r = []
            for h in self.c:
                v = V(); r.append(v.x if self.d.PdhGetFormattedCounterValue(h, 0x200, None, C.byref(v)) == 0 else float("nan"))
            self.v.append(r)

    def show(self, n0):
        import numpy as np; a = np.nanmean(np.array(self.v[n0:]), 0); self.on = False; return f"CPU クロック P {a[:12].mean():.0f}% (いちばん速い {np.nanmax(a[:12]):.0f}%) E {a[12:].mean():.0f}%" if len(a) >= 20 else "CPU クロック ?"


def bat():
    """会話用の起動ファイル (TR_BAT) を、画面を出さずに同じ設定で動かして、ちゃんと答えるか、速さはいくつかを見る"""
    import json, re, urllib.request
    wait()
    name = env("TR_BAT", "")
    if not re.fullmatch(r"Glimmer-[\w-]+\.bat", name):
        raise ValueError("使えない名前")
    e, cmd = read_bat(name)
    log = L.LOOP / "bat-test.log"
    cmd = re.sub(r"--log-file \S+", lambda _: f"--log-file {log}", cmd)
    if env("TR_NODRAFT", "") == "1":  # 下書きなしで、1語ずつの速さだけを見る
        cmd = re.sub(r"--spec-\S+ \S+|-lcd \S+", "", cmd)
    m0 = mem(); p = subprocess.Popen(cmd, env=e, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    u, smi, f_ = "http://127.0.0.1:8080", None, L.LOOP / "smi.txt"
    try:  # GPU のクロック・電力・温度・メモリを、0.5秒ごとに記録する
        smi = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used,memory.total", "--format=csv,noheader,nounits", "-lms", "500"], stdout=open(f_, "w"), stderr=subprocess.DEVNULL)
    except OSError:
        pass
    try:
        ck = Clock()
    except Exception as x:
        ck = None; say(f"  CPU のクロックは測れません {x}")
    try:
        t = time.time()
        while True:
            if p.poll() is not None:
                raise RuntimeError(f"起動できません {p.returncode} " + (log.read_text(encoding="utf-8", errors="replace")[-500:] if log.exists() else ""))
            try:
                if urllib.request.urlopen(u + "/health", timeout=2).status == 200:
                    break
            except OSError:
                pass
            if time.time() - t > 300:
                raise RuntimeError("起動に5分より長くかかった")
            time.sleep(1)
        say(f"起動 {time.time() - t:.0f}秒、画面 {len(urllib.request.urlopen(u + '/', timeout=20).read())} バイト、メモリの空き {m0[0]:.1f} → {mem()[0]:.1f}GB (全部で {m0[1]:.1f}GB)")
        S, n0, k0 = [0, 0., 0, 0], len(f_.read_text().splitlines()) if smi else 0, len(ck.v) if ck else 0
        for q in ("日本の四季について、やさしく説明して。", "おすすめの朝ごはんを3つ教えて。", "Write a short Python function that checks whether a string is a palindrome.", "夜空の星はなぜまたたくの？"):
            b = json.dumps({"messages": [{"role": "user", "content": q}], "max_tokens": 400, "seed": 1}).encode()
            r = json.load(urllib.request.urlopen(urllib.request.Request(u + "/v1/chat/completions", b, {"Content-Type": "application/json"}), timeout=300)); k = r["timings"]; n, ms, dn, ok = k["predicted_n"], k["predicted_ms"], k.get("draft_n", 0), k.get("draft_n_accepted", 0); S = [x + y for x, y in zip(S, (n, ms, dn, ok))]
            say(f"{k['predicted_per_second']:.2f} tok/s {n}語 (計算 {n - ok}回、1回 {ms / max(1, n - ok):.2f}ms、下書き {ok}/{dn}) [{q}] {(r['choices'][0]['message'].get('content') or '')[:100]!r}")
        say(f"  合わせて {1e3 * S[0] / S[1]:.2f} tok/s、計算1回 {S[1] / max(1, S[0] - S[3]):.2f}ms、1回に進む語 {S[0] / max(1, S[0] - S[3]):.3f}、下書き {S[3]}/{S[2]}")
        say(f"  メモリの空き {mem()[0]:.1f}GB")
        if ck:
            say("  " + ck.show(k0))
        if env("TR_LONG", "") == "1":  # 長い質問を読む速さ
            x = (L.LOOP.parent / "glimmer_bench.py").read_text(encoding="utf-8")[:7000]; b = json.dumps({"messages": [{"role": "user", "content": x + "\n\nこのプログラムは何をするもの？ 1文で。"}], "max_tokens": 60, "seed": 1}).encode(); r = json.load(urllib.request.urlopen(urllib.request.Request(u + "/v1/chat/completions", b, {"Content-Type": "application/json"}), timeout=600)); k = r["timings"]; say(f"  長い質問: {k['prompt_n']}語を読むのに {k['prompt_ms'] / 1e3:.1f}秒 ({k['prompt_per_second']:.0f} tok/s)、そのあと {k['predicted_per_second']:.2f} tok/s {(r['choices'][0]['message'].get('content') or '')[:80]!r}")
        if smi:
            v = [[float(x) for x in r.split(",")] for r in f_.read_text().splitlines()[n0:-1] if r.count(",") == 5]; a = [sum(x) / len(v) for x in zip(*v)]; say(f"  GPU クロック {a[0]:.0f}MHz (メモリ {a[1]:.0f}MHz)、{a[2]:.0f}W、最高 {max(r[3] for r in v):.0f}度、メモリ {a[4]:.0f}/{a[5]:.0f}MB")
    finally:
        if smi:
            smi.kill()
        p.kill(); p.wait()


if __name__ == "__main__":
    main()
