# 自作の llama-server（muse-server.exe）

llama.cpp b13565（223a76a）に、次の2つを足したもの。GPU と CPU の部品（ggml-cuda.dll、ggml-cpu-alderlake.dll など）は今までのものをそのまま使う。

1. **段取りの使い回し**（`src/llama-context.cpp`）：確かめる語数が変わるたびに、計算の段取り（2,797個の計算の並び）を作り直していた。語数ごとに取っておく。計算用のメモリは共有するので、GPU メモリは増えない。`MUSE_SLOTS=0` で切れる
2. **下書き係の専用の計算**（`common/muse-draft.h`）：llama.cpp では1回に3〜4つの計算グラフを動かしていたのを、1つにまとめて 8bit の整数で計算する。採用された語の鍵と中身だけを覚える。`MUSE_DRAFT=0` で切れる

言い回しの先読みのしきい値（`common/ngram-cache.cpp`）も、これまで DLL を直接書きかえていたのと同じ値にしてある。

## 作り方（Linux から Windows 用を作る）
zig 0.17.1 の `zig c++ -target x86_64-windows-gnu -mcpu=alderlake`。公式の `ggml.dll`・`ggml-base.dll`・`libomp.dll` から .def と .dll.a を作ってつなぐ。

    git apply llama-b13565.patch; cp muse-draft.h common/
    cmake -G Ninja -DCMAKE_TOOLCHAIN_FILE=tc.cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_USE_SYSTEM_GGML=ON -Dggml_DIR=(ggml-config.cmake の場所) -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_CONNECT=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
    ninja llama-server

画面（Web UI）は入っていない。

## 確かめたこと
- `test_slots.cpp`：語数を変えながら60回計算して、使い回しあり・なしで答えの数字が1ビットも変わらない（小さいモデル3つ）
- `test_draft.cpp`：下書き係 d1 で、llama.cpp の計算と出口の差が約1.2%。でたらめな入力でも422語中403語が同じ（違うのは1位と2位がほぼ同点のところ）
