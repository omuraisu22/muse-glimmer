#!/usr/bin/env python3
"""自作の計算処理 (ggml-cpu-alderlake.dll の差し替え) を、公式の llama.cpp と比べる。放置で約50分。
1. glimmer\\llama-fast に、CPU用のDLLだけ差し替えた llama.cpp を置く (公式のフォルダは変えない)
2. 語数を8の倍数にした V110 を作る
3. 本物のモデルで、答えが公式版と同じかを確かめる
4. 速さを2周比べる
途中で止まっても、もう一度開けば続きから進む。
"""
import json, os, re, shutil, subprocess, sys, time, urllib.request
import glimmer_fast as gf
import glimmer_fit as fit  # noqa: F401  ("ub"、"kvgpu"、"ctx" の指定を足す)
import glimmer_home as gh
import glimmer_vocab as gv

G = gf.G
OFFICIAL, FAST = G / "llama.cpp", G / "llama-fast"
DLL = gf.ROOT / "muse-kernel" / "ggml-cpu-alderlake.dll"
OUT, LOG = G / "kernel-results.txt", G / "kernel.log"
V110 = G / r"D:\MuseWorkspace\glimmer-old\to-hdd-1229\glimmer\Muse-Glimmer-1.5-30B-MIX-V110.gguf"
MODELS = {"MIX": gh.FILES["MIX"], "V108": gh.FILES["V108"], "V110": V110}
B = {"t": 14, "kvgpu": 1, "ctx": 16384, "gpu": 41, "ub": 64}
NG, DF = {"ngram": [8, 2, 16]}, {"dflash": [0, 3], "v2": True}
PLANS = [
    ("公式 V108 + n-gram (今の設定)", OFFICIAL, "V108", {**B, **NG}),
    ("自作 V108 + n-gram", FAST, "V108", {**B, **NG}),
    ("公式 V110 + n-gram", OFFICIAL, "V110", {**B, **NG}),
    ("自作 V110 + n-gram", FAST, "V110", {**B, **NG}),
    ("自作 V110 + n-gram 長め(32)", FAST, "V110", {**B, "ngram": [8, 2, 32]}),
    ("自作 V110 下書きなし", FAST, "V110", B),
    ("公式 MIX + DFlash-2", OFFICIAL, "MIX", {**B, **DF}),
    ("自作 MIX + DFlash-2", FAST, "MIX", {**B, **DF}),
    ("自作 MIX + n-gram + DFlash-2", FAST, "MIX", {**B, **DF, **NG}),
]


def rows():
    return [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines()] if OUT.exists() else []


def save(d):
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")


def post(base, prompt, n):  # 速さに加えて、書いた文章も残す
    body = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": n,
                       "temperature": 0, "cache_prompt": False}).encode()
    q = urllib.request.Request(base + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=1200) as r:
        d = json.load(r)
    return {**d["timings"], "text": d["choices"][0]["message"]}


gf.post = post


def setup():
    FAST.mkdir(exist_ok=True)
    for f in OFFICIAL.iterdir():
        t = FAST / f.name
        if f.is_file() and not f.name.startswith("ggml-cpu-") and not t.exists():
            try:
                os.link(f, t)  # 同じ中身を共有し、容量を増やさない
            except OSError:
                shutil.copy2(f, t)
    shutil.copy2(DLL, FAST / DLL.name)


def check(name, folder):
    """まとめて計算する処理をCPUに任せ (--no-op-offload)、文章の自然さの点数が公式と同じかを見る"""
    log = G / f"kernel-check-{folder.name}.log"
    exe = folder / ("llama-perplexity.exe" if os.name == "nt" else "llama-perplexity")
    cmd = [str(exe), "-m", str(V110), "-f", str(gf.ROOT / "glimmer-quality-jaen.txt"), "-c", "2048", "-b", "2048",
           "-ub", "64", "--chunks", "3", "-fa", "on", "-t", "14", "-ngl", "99", "-ncffn", "16",
           "-ot", r"\boutput\.weight=CPU", "--no-op-offload"]
    t = time.time()
    with open(log, "w", encoding="utf-8") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    s = log.read_text(encoding="utf-8", errors="replace")
    ppl = re.findall(r"\[\d+\]([0-9.]+)", s)
    per = re.search(r"([0-9.]+) seconds per pass", s)
    print(f"  {name}: 点数 {ppl}  1区切り {per[1] if per else '?'}秒 (終了コード {code})", flush=True)
    save({"kind": "check", "name": name, "ppl": ppl, "sec": per and per[1], "code": code, "total": time.time() - t})
    return ppl if not code else None


def main():
    print("電源につなぎ、ほかのアプリは閉じてください (約50分、放置でOK)\n", flush=True)
    setup()
    if not V110.exists():
        print("[1] V110 を作る", flush=True)
        gv.build(gh.FILES["MIX"], V110, json.loads((gf.ROOT / "glimmer-vocab-v110.json").read_text())["V110"])
    if not any(r["kind"] == "check" and r["name"] == "自作" and r["ppl"] for r in rows()):
        print("[2] 答えが同じかの確認 (約10分)", flush=True)
        a, b = check("公式", OFFICIAL), check("自作", FAST)
        if not b:
            sys.exit("自作版が動きませんでした。Claudeに「終わった」と伝えてください。")
        if not a or len(a) != len(b) or any(abs(float(x) - float(y)) > 0.01 for x, y in zip(a, b)):
            print("  ※ 点数がずれています。速さの計測は続けますが、普段使いはまだしないでください。", flush=True)
    print("\n[3] 速さ (2周)\n  新規作成 |  修正作業 | 設定", flush=True)
    done = {(r["name"], r["round"]) for r in rows() if r["kind"] == "speed" and r["result"]}
    exe = gf.SERVER.name
    for rnd in range(2):
        for name, folder, model, c in PLANS:
            if (name, rnd) in done:
                continue
            gf.SERVER, gf.MODEL = folder / exe, MODELS[model]
            res = gf.trial(c, LOG)
            save({"kind": "speed", "name": name, "round": rnd, "plan": c, "result": res})
            if res:
                print(f"  {res['new']['predicted_per_second']:6.2f}   |  {res['edit']['predicted_per_second']:6.2f}   | {name}", flush=True)
            else:
                print(f"  起動失敗  | {name}", flush=True)
            time.sleep(10)
    print("\n全部終わりました。Claudeに「終わった」と伝えてください。", flush=True)


if __name__ == "__main__":
    main()
