#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "muse_kernel.h"
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include "muse_gemm.h"
#include "muse_iq2.h"
#endif

bool muse_mm_supported(const struct ggml_tensor * dst) {
#ifdef MUSE_GEMM
    const struct ggml_tensor * a = dst->src[0], * b = dst->src[1];
    if (a->extra || dst->type != GGML_TYPE_F32 || dst->ne[2] != 1 || dst->ne[3] != 1 || (b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_Q8_K)) return false;
    if (a->type == GGML_TYPE_IQ2_XXS) return true;
    return (a->type == GGML_TYPE_Q2_K || a->type == GGML_TYPE_Q3_K) && b->ne[1] >= 3;
#else
    (void) dst;
    return false;
#endif
}

void muse_mm(enum ggml_type t, int n, const char * x, size_t bx, int nr, const char * y, size_t by, int nc, char * dst, size_t bd) {
#ifdef MUSE_GEMM
    if (t == GGML_TYPE_IQ2_XXS) muse_iq2(n, x, bx, nr, y, by, nc, dst, bd, iq2xxs_grid);
    else muse_gemm(t == GGML_TYPE_Q3_K, n, x, bx, nr, y, by, nc, dst, bd);
#endif
}
