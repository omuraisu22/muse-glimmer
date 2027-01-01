#!/usr/bin/env python3
"""下書き係の学習に使う文章を、本体 (V141+e7) 自身に書かせる。本家 (EAGLE-3・DFlash 2) と同じく、質問は用意して、答えは本体に作らせる。
はじめに手元の質問 (glimmer-train2.npz の950個) に答えさせ、終わったら、例を3つ見せて新しい質問も作らせる (その文章も学習に使う)。
1つ書けるたびに loop/own.jsonl に足すので、いつ止めても続きから始められる。TR_MAX 個書くか、TR_MIN 分たったら終わる。
終わると loop/glimmer-own.npz (学習用) と glimmer-ownval.npz (確かめ用) にまとめる。TR_NP: 同時に書かせる数"""
import json, os, queue, random, socket, subprocess, sys, threading, time, urllib.request
from pathlib import Path

import numpy as np
import glimmer_fast as gf
import glimmer_loop as L
import glimmer_rest as rest

env = os.environ.get
LOOP = L.LOOP
OWN, SEED = LOOP / "own.jsonl", LOOP / "seed-prompts.json"
NP, MAX, MIN, LEN = int(env("TR_NP", "8")), int(env("TR_MAX", "3500")), float(env("TR_MIN", "600")), int(env("TR_LEN", "700"))
LOCK = threading.Lock()


def call(base, path, body, t=1800):
    q = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=t) as r:
        return json.load(r)


def done():
    if not OWN.exists():
        return []
    out = []
    for x in OWN.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(x))
        except ValueError:
            pass  # 書いている途中で止まった行
    return out


def write(base, prompt, tag):  # 1つ答えさせて、単語番号の列にする
    m = [{"role": "user", "content": prompt}]
    kw = {"reasoning_effort": "low"}
    r = call(base, "/v1/chat/completions", {"messages": m, "max_tokens": LEN, "seed": random.randrange(1 << 30), "cache_prompt": True, "chat_template_kwargs": kw})  # はじめの決まり文句は、読んだものを使い回す
    c = r["choices"][0]; t = c["message"]
    think, say_ = t.get("reasoning_content") or "", t.get("content") or ""
    p = call(base, "/apply-template", {"messages": m, "chat_template_kwargs": kw})["prompt"]
    end = c.get("finish_reason") == "stop"
    x = p + " to=self<|message|>" + think if think else p + " to=user<|message|>" + say_
    if think and say_:
        x += "<|eom|><|start|>assistant to=user<|message|>" + say_
    if end:
        x += "<|eot|>"
    tok = lambda s: call(base, "/tokenize", {"content": s, "add_special": False, "parse_special": True})["tokens"]
    a, b = tok(x), tok(p)
    d = {"tag": tag, "q": prompt, "think": think, "say": say_, "end": end, "n": r["usage"]["completion_tokens"], "np": r["usage"]["prompt_tokens"], "p": len(b), "ids": a}
    with LOCK, open(OWN, "a", encoding="utf-8") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return d


def bench(c, log):
    """同時に何個・どの設定で書かせると速いかを、短く測り比べる。TR_BENCH: 「同時の数:文脈の長さ:一度に計算する語数:追加の設定」を空白で区切って並べる"""
    from glimmer_core import say
    for spec in env("TR_BENCH").split():
        n, ctx, ub, *ex = spec.split(":")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        a = gf.command({**c, "ctx": int(ctx), "ub": int(ub)}, port)
        for k, v in (("-np", n), ("-c", ctx), ("-ub", ub)):
            a[a.index(k) + 1] = v
        a += ["--kv-unified"] + [y for y in ex if y in ("--no-kv-offload", "--no-cont-batching", "--no-warmup")]
        with open(log, "a", encoding="utf-8") as lf:
            lf.write(f"\n===== bench {spec} {' '.join(a[3:])}\n"); lf.flush()
            p = subprocess.Popen(a, stdout=lf, stderr=lf); gf.RUN[:] = [p]
            try:
                end = time.time() + 120
                while time.time() < end and p.poll() is None:
                    try:
                        with urllib.request.urlopen(base + "/health", timeout=3) as q:
                            if q.status == 200:
                                break
                    except OSError:
                        time.sleep(.5)
                call(base, "/completion", {"prompt": "こんにちは", "n_predict": 4})
                R = []
                T = [threading.Thread(target=lambda i=i: R.append(call(base, "/completion", {"prompt": f"{i}番目の町について、歴史と名物を長く説明します。" * 6, "n_predict": 60, "ignore_eos": True, "cache_prompt": False})["timings"])) for i in range(int(n))]
                t0 = time.time(); [t.start() for t in T]; time.sleep(4)
                mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,power.draw,clocks.sm", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
                [t.join() for t in T]; s = time.time() - t0
                g = max(q["predicted_ms"] for q in R) / 1000
                say(f"  {spec}: 書く速さ 合計 {sum(q['predicted_n'] for q in R) / g:.1f} tok/s、質問を読む {sum(q['prompt_n'] for q in R)}語 {max(q['prompt_ms'] for q in R) / 1000:.1f}秒、全部で {s:.1f}秒、GPU {mem}")
            except Exception as e:
                say(f"  {spec}: 失敗 {type(e).__name__} {str(e)[:150]}")
            finally:
                p.terminate()
                try:
                    p.wait(20)
                except subprocess.TimeoutExpired:
                    p.kill()
                time.sleep(2)
    return None


def run(c, log):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    a = gf.command(c, port)
    a[a.index("-np") + 1] = str(NP)
    a.append("--kv-unified")  # 全員分の記憶を1つにまとめる。別々だと、1回の計算が3倍以上遅い
    with open(log, "a", encoding="utf-8") as lf:
        p = subprocess.Popen(a, stdout=lf, stderr=lf)
        gf.RUN[:] = [p]
        try:
            end = time.time() + 300
            while True:
                if p.poll() is not None or time.time() > end:
                    raise RuntimeError("llama-server が起動しませんでした")
                try:
                    with urllib.request.urlopen(base + "/health", timeout=3) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(1)
            work(base, p)
        finally:
            p.terminate()
            try:
                p.wait(20)
            except subprocess.TimeoutExpired:
                p.kill()
    return None


def work(base, server):
    seed = json.loads(SEED.read_text(encoding="utf-8"))  # [{"q": 質問, "k": ja/en/code}, ...]
    old = done()
    did = {d["q"] for d in old}
    todo = [s for s in seed if s["q"] not in did]
    fresh = [d["say"].strip() for d in old if d["tag"].startswith("new-") and 5 < len(d["say"].strip()) < 1500 and d["end"]]
    fresh = [(q, "ja") for q in fresh if q not in did]
    n0, t0, words, count = len(old), time.time(), [0], [0]
    by = {k: [s["q"] for s in seed if s["k"] == k and len(s["q"]) < 500] for k in ("ja", "en", "code")}
    from glimmer_core import say
    say(f"V141 に文章を書かせます (いま {n0}個、残りの質問 {len(todo)}個、同時に{NP}個)")

    def one():
        bad = 0
        while n0 + count[0] < MAX and time.time() - t0 < MIN * 60 and server.poll() is None and bad < 5:
            with LOCK:
                if todo:
                    s = todo.pop(0); q, tag = s["q"], "seed-" + s["k"]
                elif fresh:
                    q, k = fresh.pop(random.randrange(len(fresh))); tag = "own-" + k
                else:
                    k = random.choices(("ja", "en", "code"), (5, 3, 2))[0]
                    ex = "\n\n".join(f"【例{i + 1}】\n{e}" for i, e in enumerate(random.sample(by[k], 3)))
                    lang = {"ja": "日本語で", "en": "英語 (English) で", "code": "プログラミングについて、日本語か英語で"}[k]
                    q, tag = f"次の3つは、AIへの依頼の例です。\n\n{ex}\n\nこれらとは話題も形もちがう新しい依頼を1つだけ、{lang}書いてください。依頼の文だけを書き、答えや説明は書かないでください。", "new-" + k
            try:
                d = write(base, q, tag)
            except (OSError, KeyError, ValueError) as e:
                bad += 1; print("   ", type(e).__name__, str(e)[:120], flush=True); time.sleep(2)
                continue
            bad = 0
            with LOCK:
                count[0] += 1; words[0] += d["n"]
                g = d["say"].strip()
                if tag.startswith("new-") and d["end"] and 5 < len(g) < 1500 and g not in did:
                    did.add(g); fresh.append((g, tag[4:]))
                if count[0] % 20 == 0:
                    s = time.time() - t0
                    say(f"  {n0 + count[0]}個、今回 {words[0]}語、{words[0] / s:.1f} tok/s ({s / 60:.0f}分)")
    T = [threading.Thread(target=one, daemon=True) for _ in range(NP)]
    [t.start() for t in T]; [t.join() for t in T]
    s = time.time() - t0
    say(f"書けました: 今回 {count[0]}個 {words[0]}語、平均 {words[0] / max(1, s):.1f} tok/s")


def pack():
    def loop(t):  # 同じ文のくり返しの割合
        g = [t[i:i + 12] for i in range(max(0, len(t) - 12))]
        return 1 - len(set(g)) / max(1, len(g))
    ds = [d for d in done() if d["n"] >= 12 and d["p"] < 900 and not d["tag"].startswith("new-")]  # 質問づくりの分は、答えが短いので使わない
    ds = [d for d in ds if "\ufffd" not in d["say"] and loop(d["say"]) < .5]  # 文字化けと、くり返しを除く
    keep = np.load(LOOP / "glimmer-data2.npz")["keep"]
    N, rng = 1024, random.Random(3)
    ok = [d for d in ds if d["p"] < len(d["ids"]) <= N * 2]
    rng.shuffle(ok)
    v = min(40, len(ok) // 10)
    for name, key, part in (("glimmer-ownval.npz", "oval", ok[:v]), ("glimmer-own.npz", "tr", ok[v:])):
        ids = np.zeros((len(part), N), np.int64); n, p, ja = [], [], []
        for i, d in enumerate(part):
            x = keep[np.array(d["ids"][:N])]
            ids[i, :len(x)] = x; n.append(len(x)); p.append(min(d["p"], len(x) - 1)); ja.append(any("ぁ" <= c <= "ヶ" for c in d["say"][:400] + d["q"][-200:]))
        np.savez(LOOP / name, **{f"{key}_ids": ids, f"{key}_p": np.array(p), f"{key}_n": np.array(n), f"{key}_ja": np.array(ja), f"{key}_src": np.array([d["tag"] for d in part])})
    from glimmer_core import say
    say(f"まとめました: 学習用 {len(ok) - v}個、確かめ用 {v}個、答えの語数 {sum(d['n'] for d in ok)}")


def main():
    if env("TR_STAGE", "") == "pack":
        return pack()
    def leave(why):
        L.halt(why); os._exit(3 if why == "stop" else 4)
    rest.watch(leave)
    j = json.loads((LOOP / "job-197.json").read_text(encoding="utf-8"))
    j["args"], j["plan"] = {"--poll": "100"}, {"ngram": 0, "ctx": int(env("TR_CTX", "16384"))}
    j["env"] = {k: v for k, v in j["env"].items() if not k.endswith("_LOG")}
    gf.trial = bench if env("TR_BENCH", "") else run
    try:
        L.speed(j)
    except L.Again:
        sys.exit(4)
    if env("TR_BENCH", ""):
        return
    pack()


if __name__ == "__main__":
    main()
