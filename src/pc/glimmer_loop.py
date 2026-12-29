#!/usr/bin/env python3
"""Glimmer の測定係。loop フォルダに置かれた「測定の指示 (job-*.json)」を順番に実行し、結果 (result-*.json) を書く。
できるのは Glimmer の測定と、測定に使う補助ファイル・試作モデル (V12x、TR) の作成だけ。普段使う設定やモデルは変えない。
止めるときは、この画面を閉じる。6時間なにも指示がなければ自分で終わる。
全画面のゲームが始まったら測定をやめて休み、終わったら同じ測定をやり直す。
"""
import json, os, re, shutil, subprocess, time, traceback
from pathlib import Path
import glimmer_fast as gf
import glimmer_kernel as gk
import glimmer_rest as rest

ROOT, G = gf.ROOT, gf.G
LOOP, SEL, TR = ROOT / "loop", G / "llama-sel", G / "llama-tr"
VENV = ROOT / "bonsai" / ".venv" / "Scripts" / "python.exe"
TOOLS = {"glimmer_tr.py", "glimmer_gputest.py", "glimmer_fix.py"}  # 測定係が動かしてよいプログラム
Q8 = r"D:\MuseWorkspace\glimmer-src\Muse-Glimmer-1.5-30B-Q8_0.gguf"
gk.MODELS["IQ3"] = Path(r"D:\MuseWorkspace\glimmer-old\Muse-Glimmer-1.5-30B-IQ3_XXS.gguf")  # 最初の3bit版 (比べる用)
NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,60}")
ENV = {"MUSE_TR", "MUSE_TR_LOG", "MUSE_FFN", "MUSE_FFN_KEEP", "MUSE_FFN_LOG", "MUSE_OUT", "MUSE_OUT_RANGE", "MUSE_OUT_LOG", "GGML_CUDA_GRAPH_OPT"}
PLAN = {"t", "kvgpu", "ctx", "gpu", "ub", "ngram"}
# 測定で変えてよい llama-server の設定 (値は数字か決まった名前、ファイルは loop の中だけ)
FLAGS = {"--spec-type", "--poll", "--prio", "-t", "-tb", "-ub", "-b", "-C", "--cpu-strict", "-ncffn", "--spec-draft-n-max", "--spec-draft-n-min",
         "--spec-ngram-mod-n-match", "--spec-ngram-mod-n-min", "--spec-ngram-mod-n-max", "-ngld", "-ctk", "-ctv", "-c"}
FILES = {"-lcd": "dynamic", "-lcs": "static", "--model-draft": "draft"}
VALUE = re.compile(r"[A-Za-z0-9_.,-]{1,60}")
_command = gf.command
EXTRA = {}
WHY = []  # 測定を途中でやめたわけ


class Again(Exception):
    """途中でやめたので、あとでやり直す"""


def command(c, port, **kw):  # 指定された設定だけを上書きする
    a = _command(c, port, **kw)
    for k, v in EXTRA.items():
        if k in a:
            a[a.index(k) + 1] = v
        else:
            a += [k, v]
    return a


gf.command = command


def safe(n):  # loop フォルダの中のファイル名だけを許す
    if not NAME.fullmatch(n) or ".." in n:
        raise ValueError(f"使えない名前: {n}")
    return LOOP / n


def setup(dll):
    SEL.mkdir(exist_ok=True)
    for f in gk.OFFICIAL.iterdir():
        t = SEL / f.name
        if f.is_file() and not f.name.startswith("ggml-cpu-") and not t.exists():
            try:
                os.link(f, t)  # 容量は増えない
            except OSError:
                shutil.copy2(f, t)
    shutil.copy2(safe(dll), SEL / "ggml-cpu-alderlake.dll")


def link(src, t):  # 容量を増やさずに置く。すでにあるファイルは変えない
    if not t.exists():
        try:
            os.link(src, t)
        except OSError:
            shutil.copy2(src, t)


def swap(src, t):  # 置きかえる。同じ中身を共有しているほかのファイルを書きかえないように、別のファイルとして置く
    p = t.with_name(t.name + ".part")
    shutil.copy2(src, p)
    os.replace(p, t)


def setup_tr(cpu, cuda):  # 自作の形式を GPU で計算するフォルダ (llama-tr)。公式のファイルは変えない
    TR.mkdir(exist_ok=True)
    for f in gk.OFFICIAL.iterdir():
        if f.is_file() and not f.name.startswith("ggml-cpu-") and f.name != "cudart64_12.dll":
            link(f, TR / f.name)
    link(gk.OFFICIAL / "cudart64_12.dll", TR / "cudart64_12r.dll")
    p = LOOP / "llama-common-phrases.dll"  # 外れにくい先読み。入れ忘れると、外れる下書きが増えて約1割遅くなる
    if p.exists():
        swap(p, TR / "llama-common.dll")
    swap(safe(cpu), TR / "ggml-cpu-alderlake.dll")
    swap(safe(cuda), TR / "cudart64_12.dll")


def tool(j):  # 決まったプログラムを、最後まで動かす
    if j["file"] not in TOOLS or any(not k.startswith("TR_") for k in j.get("env", {})):
        raise ValueError("使えない指示です")
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", **{k: str(v) for k, v in j.get("env", {}).items()}}
    out = []
    while True:
        p = subprocess.Popen([str(VENV), str(ROOT / j["file"]), *[str(safe(a)) if a.endswith(".json") else str(a) for a in j.get("argv", [])]], cwd=ROOT, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for x in p.stdout:
            out.append(x.rstrip())
            print("    " + x.rstrip(), flush=True)
        e = p.wait()
        if e == 3 or rest.stopped():
            raise Again("stop")
        if e != 4:
            return {"ok": e == 0, "code": e, "out": "\n".join(out)[-20000:]}
        print("    ゲームのあいだ、休んでいます。終わって2分たつと再開します。", flush=True)
        if not rest.wait():
            raise Again("stop")


def make(j):
    setup(j["dll"])
    out = safe(j["out"])
    if out.exists() and not j.get("force"):
        return {"ok": True, "size": out.stat().st_size, "note": "作成ずみ"}
    exe = SEL / "muse-make.exe"
    shutil.copy2(safe("muse-make.exe"), exe)
    t = time.time()
    r = subprocess.run([str(exe), Q8, str(safe(j["calib"])), str(out)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return {"ok": r.returncode == 0, "sec": time.time() - t, "out": (r.stdout + r.stderr)[-800:], "size": out.stat().st_size if out.exists() else 0}


def build(j):  # 直し方くらべ (glimmer_fix.py) の結果から、試作モデルを組み立てる
    s = j["spec"]
    if not re.fullmatch(r"V12\d", s["name"]) or set(s) - {"name", "auto", "pick", "mix", "graft", "scale"}:
        raise ValueError("使えない指示です")
    f = safe("build.json")
    f.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    r = subprocess.run([str(ROOT / "bonsai" / ".venv" / "Scripts" / "python.exe"), str(ROOT / "glimmer_build.py"), str(f)],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (r.stdout + r.stderr).strip()
    print("    " + "\n    ".join(x for x in out.splitlines() if "/731" not in x), flush=True)
    return {"ok": r.returncode == 0, "out": out[-3000:]}


def speed(j):
    for p in [*G.glob("Muse-Glimmer-1.5-30B-V12?.gguf"), *G.glob("Muse-Glimmer-1.5-30B-TR-*.gguf")]:
        gk.MODELS[p.stem.rsplit("-", 1)[1]] = p
    env = {k: str(v) for k, v in j.get("env", {}).items()}
    if set(env) - ENV or set(j.get("plan", {})) - PLAN:
        raise ValueError("使えない設定があります")
    for k in ("MUSE_TR", "MUSE_TR_LOG", "MUSE_FFN", "MUSE_FFN_LOG", "MUSE_OUT", "MUSE_OUT_LOG"):
        if env.get(k):
            env[k] = str(safe(env[k]))
    if j.get("tr"):
        setup_tr(j["dll"], j["tr"])
        folder = TR
    elif j.get("dll"):
        setup(j["dll"])
        folder = SEL
    else:
        folder = gk.FAST  # 今の最速版
    for k in ENV:
        os.environ.pop(k, None)
    os.environ.update(env)
    os.environ["GGML_CPU_TILED_MM"] = "0"
    gf.SERVER, gf.MODEL = folder / gf.SERVER.name, gk.MODELS[j.get("model", "V110")]
    EXTRA.clear()
    for k, v in j.get("args", {}).items():
        if k in FILES:
            EXTRA[k] = str(safe(v))
        elif k in FLAGS and VALUE.fullmatch(str(v)):
            EXTRA[k] = str(v)
        else:
            raise ValueError(f"使えない設定: {k} {v}")
    c = {**gk.B, **gk.NG, **j.get("plan", {})}
    if not c.get("ngram"):
        c.pop("ngram", None)
    for k in ("MUSE_TR_LOG", "MUSE_FFN_LOG", "MUSE_OUT_LOG"):
        if k in env and os.path.exists(env[k]):
            os.remove(env[k])
    answers = []
    post = gf.post
    if j.get("ask"):  # 決まった2問のかわりに、渡された質問に答えさせて文章を残す
        def ask(base, prompt, n):
            if prompt == gf.NEW:
                for q in j["ask"]:
                    answers.append(post(base, str(q), int(j.get("n", 500))))
                    print(f"    質問 {len(answers)}/{len(j['ask'])}", flush=True)
                return answers[-1]
            return post(base, "こんにちは", 8)
        gf.post = ask
    gf.WAIT = 900 if str(gf.MODEL)[:1].upper() == "D" else 300  # HDD のモデルは、読み込みに時間がかかる
    WHY.clear()
    try:
        res = gf.trial(c, LOOP / "server.log")
    except Exception:
        if not WHY:
            raise
        res = None  # 途中でやめたときの通信の失敗
    finally:
        gf.post = post
        gf.RUN.clear()
    if WHY:
        raise Again(WHY[0])
    logs = {k: open(env[k], encoding="utf-8", errors="replace").read()[-20000:] for k in ("MUSE_TR_LOG", "MUSE_FFN_LOG", "MUSE_OUT_LOG") if k in env and os.path.exists(env[k])}
    smi = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,pstate,clocks.max.mem,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    if res:
        print(f"    会話 {res['new']['predicted_per_second']:.2f} / 修正 {res['edit']['predicted_per_second']:.2f} tok/s", flush=True)
    return {"ok": bool(res), "answers": answers, "result": res, "logs": logs, "gpu": smi}


def halt(why):  # 見張りから呼ばれる: 測定中なら、いまの llama-server だけを止める
    if getattr(gf, "RUN", None):
        WHY[:] = [why]
        try:
            gf.RUN[0].kill()
        except (OSError, IndexError):
            pass


def awake(on):
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def main():
    LOOP.mkdir(exist_ok=True)
    rest.clear()
    rest.watch(halt)
    print("Glimmer の測定係です。指示を待っています。止めるときは、この画面を閉じてください。\n", flush=True)
    for p in LOOP.glob("next-*.json"):  # 新しい版で開いたときから測るもの
        p.rename(p.with_name(p.name.replace("next-", "job-", 1)))
    last = time.time()
    while time.time() - last < 6 * 3600:
        try:
            (LOOP / "alive.txt").write_text(time.strftime("%m/%d %H:%M:%S") + " v7", encoding="utf-8")
        except OSError:
            pass  # 読まれている最中
        awake(False)
        if rest.stopped():
            print("\n止める指示が来たので、終わります。", flush=True)
            return
        for p in sorted(LOOP.glob("job-*.json")):
            r = p.with_name(p.name.replace("job-", "result-", 1))
            if r.exists():
                continue
            if rest.playing():
                print(f"  {time.strftime('%H:%M')} ゲームのあいだ、休んでいます。終わって2分たつと再開します。", flush=True)
                rest.wait()
                last = time.time()
            if rest.stopped():
                break
            try:
                j = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue  # 書いている途中
            print(f"  {time.strftime('%H:%M')} {j.get('name', p.stem)}", flush=True)
            t = time.time()
            try:
                awake(True)  # 測定中だけ、PCをスリープさせない
                d = {"make": make, "speed": speed, "build": build, "tool": tool}[j["kind"]](j)
            except Again as e:
                print("    途中でやめました。" + ("" if str(e) == "stop" else "あとでやり直します。"), flush=True)
                break
            except Exception as e:
                d = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
                print(f"    失敗: {d['error']}", flush=True)
            tmp = r.with_suffix(".tmp")
            for _ in range(10):
                try:
                    tmp.write_text(json.dumps({"name": j.get("name"), "sec": time.time() - t, **d}, ensure_ascii=False), encoding="utf-8")
                    tmp.replace(r)
                    break
                except OSError:
                    time.sleep(1)
            last = time.time()
        time.sleep(3)


if __name__ == "__main__":
    main()
