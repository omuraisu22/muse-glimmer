# 他の人の「自作の形式」（2026-12-30 に調べたもの）

数字は、それぞれの公開ページ・論文に書いてあったもの。測り方が違うので、表どうしは直接くらべられない。

## 同じ仲間（トレリス）
| 形式 | 動くところ | メモ |
|---|---|---|
| [IQ2_KT など](https://github.com/ikawrakow/ik_llama.cpp/pull/113)（ik_llama.cpp） | NVIDIA、[CPU（AVX2）](https://github.com/ikawrakow/ik_llama.cpp/pull/441) | 約2.125bit。RTX 4080 で 194 tok/s（IQ2_XXS は 208）。CPU は 7950X・8B で 10〜12.5 tok/s |
| [Pingala-8](https://github.com/Genrius-AI/pingala8-llm) | NVIDIA RTX 30〜50、Windows/Linux | 8状態、4個で1組、重みを回転させてから圧縮。Qwen3 と Llama だけ。4B で IQ2_KT より良く、14B では少し負け。読み取りは IQ2_XXS の 0.74倍、CPU は 0.56〜0.62倍 |
| [LayerFit TCQ](https://huggingface.co/netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-2bit) / [Sushi STQ](https://github.com/beamivalice/sushi) | Apple シリコンだけ | **Glimmer 1.5 の 2bit 版（9.2GB）がある。** 圧縮のあと倍率を学習するところも、うちの V132 と同じ |
| [EXL3](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-SC-2.0bpw) | NVIDIA | Glimmer の 2.0bpw で GPUメモリ 6.8GiB。6GB には入らない |
| [CPTC](https://arxiv.org/pdf/2611.22019)（論文、2026-11） | NVIDIA、x86（AVX-512）、ARM（NEON） | 掛け算2回と64バイトの表だけで読める。2bit の実効 1.948bit。コードの公開は確認できず |

正規分布の数を圧縮したときの誤差：IQ2_XXS 0.118、IQ2_XS 0.090、**うちの形式 0.075（2.06bit）**、CPTC 0.067（2bit、4^-1.948 で計算）、理論の下限 0.0625。
形式を変えるだけで減らせるのは、うまくいっても約1割。CPTC の GPU の速さは 4bit の値しか載っていない。

## スマホ向け
- [S3D8](https://graphcore-research.github.io/2026-08-24-llama-mobile/)（Graphcore と Arm）：3個を1バイトに詰める 2.7bit。**Pixel 8a で 11B のモデル（3.73GB）が 3.8 tok/s**、重みを読む速さは 12.5GB/秒。学習し直し（QAT）が前提
- [Bonsai](https://docs.prismml.com/models/bonsai-8b)（PrismML）：1bit と 3値。8B が 1.16GB / 2.18GB（GGUF）。iPhone 17 Pro Max で 44 / 27 tok/s
- 見積もり（12.5GB/秒で割った値）：Pixel 8a で 8B の 2bit（2.2GB）は 5〜6 tok/s、14B の 2bit（3.8GB）は約3 tok/s

## 形式はそのままで、選び方を良くする方法（いちばん使えそう）
1. **[YAQA](https://arxiv.org/pdf/2505.22988)：出口側も見る。** 重みを丸めるとき、入力側の関係だけでなく、出力のどれが最後の答えに効くかも使う。2bit の KL が、入力側だけの方法より 28〜37% 小さい（1B〜70B の5モデル）。形式も速さも変わらない。
   うちの変換（`glimmer_make.py`）は入力側（GPTQ と同じ考え方）だけ。うちのトレリスは出力側の 256行を1本につないでいるので、行どうしの関係をそのまま入れられる。
   ただし V132 の倍率の学習で、似た効果の一部はもう取っている。論文でも、圧縮後に学習すると差は 10〜20% に縮む（8B で 0.185 → 0.147、70B で 0.302 → 0.266）。**うちの目安はこちら。**
   手がかりの文章は少なくてもよい：Qwen3 8B で、なし 0.285、2千本 0.227、6万4千本 0.205。
   [GPTQ-2D](https://arxiv.org/pdf/2607.27042) は同じ丸めをずっと速く計算する方法（70B で 8.6日 → 1.6時間、2bit の KL は 0.242 で YAQA と同じ）。QTIP のトレリスでも動く。ただし 8B でも GPU メモリ 15.45GiB なので、6GB ではそのまま使えない。256行ごとに区切った小さい形で作る。
2. **GSQ：どの値を選ぶかを、最後の答えを見ながら学習する。** [AtomicChat の Glimmer](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF) は、7.95GB で一致率が 76.23% → 81.50%。
   **ただし、効いているのは GSQ ではなさそう**（Muse の指摘、表で確認）。同じ大きさで GSQ ありとなしを比べると、ずれは 7.46GB で 0.4520 / 0.4497、8.70GB で 0.1942 / 0.1936 とほぼ同じ。効いているのは、重みごとの bit の割り当てなど。優先しない。
3. [BCJR-QAT](https://arxiv.org/pdf/2605.10655)：トレリスのまま学習する方法。まだ1Bの1〜2層だけの結果で、計算も重い。今は使わない。

## V132 の位置（参考）
同じ IQ3_XXS（AtomicChat、11.14GB）のずれを1としたとき。文章が違うので目安。

| | 大きさ | ずれの倍率 |
|---|---|---|
| AtomicChat GSQ-RCO（作者の測定、文章） | 7.95GB | 3.8 |
| AtomicChat RCO（同上） | 8.70GB | 2.3 |
| Omko IQ2_XXS（Omko の測定） | 8.20GB | 1.5 |
| AtomicChat RCO（作者の測定） | 10.65GB | 1.0 |
| V110（うちの測定、日本語 / 英語・コード） | 8.0GB | 1.7 / 1.4 |
| **V132（同上、部品しぼりなし）** | 8.0GB | **1.07 / 0.97** |
| V132＋見積もり e2（普段使う形） | 8.0GB | 1.14 / 1.04 |

## 8〜9GB台の Glimmer（Muse が見つけたもの、元のページで確認）
- [bitizer](https://huggingface.co/bitizer/Muse-Glimmer-1.5-30B-GGUF)：8.70GB で、ずれは Wikipedia 0.1492 / C++ 0.0929 / 会話 0.2738（Q8_0 と比較、作者の測定）。Muse の数字と一致
- [Me-Daniel](https://huggingface.co/Me-Daniel/Muse-Glimmer-1.5-30B-GGUF)：確認できたのは 9.1 / 9.8 / 12.4GB。Muse の言う 8.88GB と 8.37GB は、読めた 12/23 の時点のページにはなかった

## Ora 1.9bpw（2027-01-01 に調べたもの。有力な候補）
[oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR)（Apache 2.0、6.61GB）。数字は配布ページのもの。

- 中身は EXL3 のトレリス（回転つき、mul1 の表）。重み1枚ごとに 1.5〜4bit を割り当てている。入口は IQ2_XXS（回転つき）、出口は 2bit
- ずれ（KL）は全体 0.1189。測る文章が違うので、うちの V141（日本語 0.168、英語・コード 0.094）とは直接くらべられない
- 公式の動かし方は Linux の vLLM か、ExLlamaV3（6.94GB）。どちらも GPU に全部のせる前提なので、6GB にはそのままでは入らない

うちの仕組みにのせた場合の見積もり：層の重みは約 5.93GB（全体 − 入口 0.35 − 出口 0.34）。V141 は今 GPU に約 5.69GB のせているので、CPU に置く FFN は 11層 → 3〜5層ですむ。
CPU の計算が約 9ms 減る。GPU の読み方が今と同じ速さなら約 24 tok/s、3割遅いと今と同じくらい（どちらも計算だけで、未測定）。
作るもの：EXL3 の読み方（1.5・2・2.5・3・3.5・4bit と回転）を行う GPU の計算、CPU 側の数層ぶんの形式、単語をしぼった出口。
