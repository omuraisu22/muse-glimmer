#!/usr/bin/env python3
"""Glimmer (Omko 8.2GB) の投機的デコードを実際の作業で比べ、一番速い設定を Glimmer-fast.bat にする。

C:\\MuseWorkspace に置いて glimmer-fast-test.bat から実行する。追加ダウンロードなし。
  修正作業: コードを渡して一部を直し、全体を書き直させる (同じ文が多いので先読みが当たりやすい)
  新規作成: 何もない所から書かせる
"""
import json, os, socket, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("GLIMMER_ROOT", r"C:\MuseWorkspace"))
G = ROOT / "glimmer"
SERVER = G / "llama.cpp" / ("llama-server.exe" if os.name == "nt" else "llama-server")
MODEL = G / "Muse-Glimmer-1.5-30B-llama_cpp-OM-IQ2_XXS-8.2GB.gguf"
DRAFT = G / "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf"
LAYERS = 52

CODE = """<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8">
  <title>ミニゲーム</title>
  <style>
    body { font-family: sans-serif; margin: 20px; background: #fff; color: #333; }
    section { border: 1px solid #ccc; padding: 12px; max-width: 480px; }
    input, button { padding: 8px; font-size: 16px; }
  </style>
</head>
<body>
  <section>
    <h2>数字当てゲーム</h2>
    <input id="num" type="number" min="1" max="100" placeholder="予想する数字">
    <button onclick="guess()">当てる</button>
    <button onclick="resetGuess()">リセット</button>
    <p id="result">ヒント: まだ</p>
    <p id="tries">試行回数: 0</p>
  </section>
  <script>
    let ans, tries = 0;
    function resetGuess() {
      ans = Math.floor(Math.random() * 100) + 1;
      tries = 0;
      document.getElementById('result').textContent = 'ヒント: まだ';
      document.getElementById('tries').textContent = '試行回数: 0';
      document.getElementById('num').value = '';
    }
    function guess() {
      const v = Number(document.getElementById('num').value);
      if (!v || v < 1 || v > 100) {
        document.getElementById('result').textContent = '1〜100の数字を入力してね';
        return;
      }
      tries++;
      document.getElementById('tries').textContent = '試行回数: ' + tries;
      if (v === ans) {
        document.getElementById('result').textContent = '正解！ ' + tries + ' 回で当たり';
      } else if (v < ans) {
        document.getElementById('result').textContent = 'もっと大きい数です';
      } else {
        document.getElementById('result').textContent = 'もっと小さい数です';
      }
    }
    resetGuess();
  </script>
</body>
</html>"""
EDIT = ("次のHTMLで、正解したあとは入力とボタンを押せないようにして、リセットで元に戻して。"
        "説明は不要。完全なHTMLだけを出して。\n\n" + CODE)
NEW = "SwiftUIで、項目の追加・削除・完了チェックができるToDoアプリを1ファイルで書いて。"


def command(c, port, ctx=65536, effort="low"):
    a = [str(SERVER), "-m", str(MODEL), "-c", str(ctx), "-np", "1", "-fa", "on", "--jinja",
         "--fit", "off", "-cram", "256", "--prio", "2", "-t", "14", "-ub", "256", "-lm", "mmap",
         "--host", "127.0.0.1", "--port", str(port), "--temp", "1.0", "--top-p", "0.95", "--top-k", "64",
         "--chat-template-kwargs", json.dumps({"reasoning_strength": effort, "reasoning_effort": effort}),
         "--no-kv-offload", "-ngl", "99", "-ncffn", str(LAYERS - c["gpu"]), "-ot", r"\boutput\.weight=CPU"]
    types = []
    if c.get("ngram"):
        match, nmin, nmax = c["ngram"]
        types.append("ngram-mod")
        a += ["--spec-ngram-mod-n-match", str(match), "--spec-ngram-mod-n-min", str(nmin),
              "--spec-ngram-mod-n-max", str(nmax)]
    if c.get("dflash"):
        ngld, nd = c["dflash"]
        types.append("draft-dflash")
        a += ["--model-draft", str(DRAFT), "-ngld", str(ngld), "--spec-draft-n-max", str(nd)]
    if types:
        a += ["--spec-type", ",".join(types)]
    return a


def post(base, prompt, n):
    # temperature 0 で毎回同じ条件にそろえる
    body = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": n,
                       "temperature": 0, "cache_prompt": False}).encode()
    q = urllib.request.Request(base + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=1200) as r:
        return json.load(r)["timings"]


WAIT = 300  # 起動を待つ秒数
RUN = []  # いま動かしている llama-server


def trial(c, log):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    with open(log, "a", encoding="utf-8") as lf:
        lf.write(f"\n===== {json.dumps(c)}\n")
        lf.flush()
        p = subprocess.Popen(command(c, port), stdout=lf, stderr=lf)
        RUN[:] = [p]
        try:
            end = time.time() + WAIT
            while True:
                if p.poll() is not None or time.time() > end:
                    return None
                try:
                    with urllib.request.urlopen(base + "/health", timeout=3) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(1)
            post(base, "こんにちは", 8)
            new = post(base, NEW, 300)
            edit = post(base, EDIT, 900)
            return {"new": new, "edit": edit}
        except (OSError, KeyError, ValueError):
            return None
        finally:
            p.terminate()
            try:
                p.wait(20)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def detail(t, plain_ms):
    """先読みの内訳。1回の確認にかかる時間と、1回で進むトークン数を分けて出す。"""
    drafted, ok = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
    if not drafted:
        return "先読みなし" if not plain_ms else "先読み 0回"
    steps = max(1, t["predicted_n"] - ok)  # 確認1回ごとに、当たった分+1トークン進む
    ms, gain = t["predicted_ms"] / steps, t["predicted_n"] / steps
    out = f"採択 {ok}/{drafted} ({ok / drafted:.0%})、1回 {ms:.0f}ms で {gain:.1f}トークン進む"
    if plain_ms:
        out += f"（{plain_ms * gain:.0f}ms未満なら得）"
    return out


def main():
    for f in (SERVER, MODEL):
        if not f.exists():
            sys.exit(f"見つかりません: {f}")
    plans = [{"gpu": 41}, {"gpu": 41, "ngram": [12, 4, 32]}, {"gpu": 41, "ngram": [8, 2, 16]},
             {"gpu": 38, "ngram": [12, 4, 48]}]
    if DRAFT.exists():
        plans += [{"gpu": 41, "dflash": [0, 4]}, {"gpu": 27, "dflash": [99, 5]},
                  {"gpu": 27, "dflash": [99, 5], "ngram": [12, 4, 32]}]
    log, table = G / "fast.log", G / "fast-results.txt"
    log.write_text("", encoding="utf-8")
    table.write_text("", encoding="utf-8")
    rows, plain = [], {}
    print("電源につなぎ、ほかのアプリを閉じてください。20〜30分ほどかかります。\n")
    print("  新規作成 |  修正作業 | 読み込み | 設定")
    for c in plans:
        t = trial(c, log)
        with open(table, "a", encoding="utf-8") as f:
            f.write(json.dumps({"config": c, "result": t}) + "\n")
        if not t:
            print(f"  起動失敗  {c}", flush=True)
            continue
        n, e = t["new"]["predicted_per_second"], t["edit"]["predicted_per_second"]
        rows.append((n, e, c))
        print(f"  {n:6.2f}   |  {e:6.2f}   | {t['edit']['prompt_per_second']:6.1f}   | {c}", flush=True)
        for name in ("new", "edit"):
            print(f"      {'新規' if name == 'new' else '修正'}: {detail(t[name], plain.get(name))}", flush=True)
            if len(c) == 1:
                plain[name] = t[name]["predicted_ms"] / t[name]["predicted_n"]
        time.sleep(15)
    if not rows:
        sys.exit("全部失敗しました。glimmer\\fast.log を見せてください。")
    base = max((r[0] for r in rows if len(r[2]) == 1), default=0)
    # 新規作成が1割以上遅くなる設定は選ばない
    n, e, c = max((r for r in rows if r[0] >= base * 0.9), key=lambda r: r[1])
    bat = ROOT / "Glimmer-fast.bat"
    bat.write_text("@echo off\r\nchcp 65001 >nul\r\necho Open http://127.0.0.1:8080  (close this window to stop)\r\n"
                   'start "" /min cmd /c "timeout /t 20 /nobreak >nul & start http://127.0.0.1:8080"\r\n'
                   + subprocess.list2cmdline(command(c, 8080)) + "\r\npause\r\n", encoding="utf-8", newline="")
    print(f"\n採用: 新規 {n:.1f} / 修正 {e:.1f} tok/s  {c}\n起動用: {bat}")


if __name__ == "__main__":
    main()
