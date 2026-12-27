#pragma once
// CPUに置いた層のFFNを、1トークンずつ作るときだけ「効いている部品」に絞って計算する。
#include "ggml.h"
#include "ggml-cpu-impl.h"
#ifdef __cplusplus
extern "C" {
#endif
// 融合できたら飛ばすノード数 (3) を返す。使えないときは 0 で、ふつうの計算に戻る
int muse_ffn_try(const struct ggml_cgraph * g, int n, const struct ggml_compute_params * p);
// output.weight の行列計算を肩代わりしたら 1
int muse_out_try(const struct ggml_tensor * d, const struct ggml_compute_params * p);
#ifdef __cplusplus
}
#endif
