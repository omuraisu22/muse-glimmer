#!/usr/bin/env python3
"""賢さを上げる作業の入口。測定係 (glimmer_loop.py) から呼ばれ、TR_MODE で選んだものを動かす"""
import importlib, os, sys, traceback

MODES = {"why": "glimmer_why",     # どこの圧縮が答えを悪くしているか調べる
         "make": "glimmer_make",   # 重みを自作の形式で圧縮し直して、新しいモデルを作る
         "eval": "glimmer_eval",   # モデルのファイルの賢さを測る
         "sens": "glimmer_sens",   # 重み1枚ごとの、答えへの効き方を調べる
         "watch": "glimmer_watch",  # 測定中のGPUの様子を記録する
         "est": "glimmer_est",     # 部品しぼりの、残りの見積もりを作り直す
         "grad": "glimmer_grad",   # 重みの行と単語が、最後の答えにどれだけ効くかを集める
         "learn": "glimmer_learn",  # 最後の答えを見ながら、倍率を学習する
         "draft": "glimmer_draft"}  # 自作の下書き係を作る

if __name__ == "__main__":
    for k, v in list(os.environ.items()):  # 測定係は TR_ で始まる設定だけを渡せる
        if k.startswith("TR_V2_"):
            os.environ[k[3:]] = v
    from glimmer_core import say
    try:
        importlib.import_module(MODES[os.environ.get("TR_MODE", "why")]).main()
    except KeyboardInterrupt:
        print("\n止めました。もう一度起動すると続きから始まります。")
        sys.exit(1)
    except Exception:
        say(traceback.format_exc())
        sys.exit(1)
