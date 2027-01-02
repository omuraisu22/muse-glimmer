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
         "draft": "glimmer_draft",  # 自作の下書き係を作る
         "write": "glimmer_write",  # 下書き係の学習に使う文章を、本体に書かせる
         "bench": "glimmer_bench",  # CPU の計算だけを再生して比べる
         "lab": "glimmer_lab",     # 新しい圧縮の検討
         "gain": "glimmer_gain",  # 圧縮で縮んだ分を、行ごとの倍率で戻す
         "ffn": "glimmer_ffn",     # 「効いている部品だけ計算する」層を、CPU 側に増やす
         "pack": "glimmer_pack",   # 作り直した重みから GGUF を作る
         "p15": "glimmer_p15",     # 1.5bit の形式の、詰め方と GPU の計算の確かめ
         "attr": "glimmer_attr",  # 本当のずれを、重み1枚ごとに分ける
         "know": "glimmer_know",  # 短い答えの知識の質問で、正しい答えを言えるかを測る
         "hyb": "glimmer_hyb",    # 1つの層を GPU と CPU に分けて同時に計算する案の検討
         "top": "glimmer_top",    # 大きく動いた部品だけを CPU が正確に計算し直す案の検討
         "parts": "glimmer_parts",  # 部品ごとの効き方と誤差を測る
         "cut": "glimmer_cut",  # 「分け合い」の動作と速さの確かめ用のモデルを作る
         "late": "glimmer_late",  # あまり動かない部品を、遅れて足すときの見積もり
         "lin": "glimmer_lin",  # 圧縮で残った誤差を、入力からの直線の式で取り戻せるか調べる
         "side": "glimmer_side",  # 「あと足し」: その式を作って、CPU が持つ分に足す
         "gate": "glimmer_gate",  # 0〜10層の、ゲートの1bit版を作り直す
         "front": "glimmer_front",  # 前のほうの層 (CPU) が、最後のずれをどれだけ作っているか調べる
         "fine": "glimmer_fine",  # 「清書」用のファイルを作る
         "same": "glimmer_same",  # 本物の llama.cpp の答えを、この道具の計算や元のモデルとくらべる
         "diag": "glimmer_diag",  # 圧縮の誤差の打ち消しが、正しく効いているかの調べもの
         "calib": "glimmer_calib",  # 圧縮の手がかりの量をくらべる
         "remake": "glimmer_remake",  # V160: 注意と一部の FFN を、元の重みから作り直す
         "awake": "glimmer_awake"}  # 充電中は、勝手にスリープしないようにする。TR_STAGE=why なら、寝た理由や充電の記録を見るだけ

if __name__ == "__main__":
    for k, v in list(os.environ.items()):  # 測定係は TR_ で始まる設定だけを渡せる
        if k.startswith("TR_V2_"):
            os.environ[k[3:]] = v
    quiet = os.environ.get("TR_STAGE") in ("speed", "export", "why") or os.environ.get("TR_MODE") in ("write", "bench")
    if quiet:  # 速さを測るときは、この道具自身が GPU メモリを使わないようにする (VRAM がほぼ満杯なので、87MB でもあふれて半分以下の速さになる)
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from glimmer_core import say
    if quiet:  # llama-server には GPU を見せる
        os.environ.pop("CUDA_VISIBLE_DEVICES")
    try:
        importlib.import_module(MODES[os.environ.get("TR_MODE", "why")]).main()
    except KeyboardInterrupt:
        print("\n止めました。もう一度起動すると続きから始まります。")
        sys.exit(1)
    except Exception:
        say(traceback.format_exc())
        sys.exit(1)
