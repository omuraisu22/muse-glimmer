# muse-glimmer

Muse Glimmer 1.5 30B を、家のノートPC（HP Victus 15：i7-13700H、RTX 4050 Laptop 6GB、メモリ 16GB DDR4-3200）で会話 20 tok/s にする実験。
APIは使わない。モデルや補助ファイルなどの大きなものはここに置かず、PCの `C:\MuseWorkspace` と `D:\MuseWorkspace` に置く。

## いまの状態（2027-01-01）

**`Glimmer-V141-d2.bat`：質問36個の平均 21.07 tok/s、コード修正 約39 tok/s。** V141＋見積もり e7＋自作の下書き係 d2＋自作の llama-server（[docs/draft.md](docs/draft.md)）。会話の長さは 16,384。

### 前の版（2026-12-28）

| | 会話 | コード修正 | 日本語の一致率 ※ |
|---|---|---|---|
| `Glimmer-fast.bat`（最速版、V110） | 10.6 tok/s | 21.9 tok/s | 82.7% |
| `Glimmer-20.bat`（20 tok/s版、V110＋自作DLL） | 19.8〜20.1 tok/s | 46〜48 tok/s | 81.1% |

※ 元のモデル（Q8_0）と「次の単語」が同じになる割合。文章16本（英語・コードは19本で 91.8% → 91.0%）。

- **正しい計算での測り直し: [docs/correct-eval.md](docs/correct-eval.md)**（12/28より前の「一致率」は間違い）
- 結果のくわしい表と、うまくいかなかったこと: [docs/results.md](docs/results.md)
- しくみ: [docs/how-it-works.md](docs/how-it-works.md)
- まだ速くできるかの試算: [docs/speed-ideas.md](docs/speed-ideas.md)
- V120 が悪くなった理由: [docs/v120-analysis.md](docs/v120-analysis.md)
- 直し方くらべの順位: [docs/fix-ranking.md](docs/fix-ranking.md)
- 自作の圧縮の形式（トレリス）: [docs/trellis.md](docs/trellis.md)
- 会話の長さを伸ばす: [docs/context.md](docs/context.md)
- 他の人の自作の形式: [docs/other-formats.md](docs/other-formats.md)
- 次にやること: [docs/next.md](docs/next.md)
- ネット検索: `src/pc/glimmer_web.py`（MCP。Exa の無料の入口、だめなら日本語 Wikipedia）。`llama-server` に `--mcp-servers-config` で渡す（PCでは `Glimmer-search.bat`）
- 記憶: `src/pc/glimmer_memory.py`（MCP。覚えたことをPCの `glimmer/memory.txt` に書く。外には送らない）

## 中身

| 場所 | 内容 |
|---|---|
| `src/dll/` | llama.cpp b13565 に足した自作の計算（`muse_ffn.c` が本体）。`mk.sh` で Windows 用の `ggml-cpu-alderlake.dll` を作る |
| `src/make/` | 補助ファイル（`muse-ffn.bin`、`.cols`）を作るプログラムと校正 |
| `src/pc/` | PCで使う起動用 bat と測定用プログラム |
| `src/gpu/` | 自作の形式の GPU 用の計算・圧縮と、`cudart64_12.dll` の代わりの DLL |
| `research/` | 作業場での実験に使ったスクリプト（作業場のパスが入ったまま。記録用） |
| `results/` | 測定の生データ。`speed.json`＝速さ、`questions.json`＝質問への答え全部、`*.log`＝賢さの計算 |
