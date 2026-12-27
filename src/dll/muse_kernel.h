#pragma once
#include "ggml.h"
#ifdef __cplusplus
extern "C" {
#endif
bool muse_mm_supported(const struct ggml_tensor * dst);
void muse_mm(enum ggml_type t, int n, const char * x, size_t bx, int nr, const char * y, size_t by, int nc, char * dst, size_t bd);
#ifdef __cplusplus
}
#endif
