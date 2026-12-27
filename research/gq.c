// IQ2_XXS の中身 (容量と形式はそのまま) を、出力のずれが小さくなるように選び直す。
// 目的: 行ごとに r = q - w として r H r' を最小にする。H = 入力どうしの相関 (E x E)。32個ずつの座標降下
#define GGML_COMMON_IMPL_C
#define GGML_COMMON_DECL_C
#include "ggml.h"
#include "ggml-common.h"
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define CH 256
static float GR[8][256] __attribute__((aligned(64)));   // grid[j][g] * 0.125
static float SG[128][8];
static void init(void) {
    for (int g = 0; g < 256; g++) for (int j = 0; j < 8; j++) GR[j][g] = ((const uint8_t *) &iq2xxs_grid[g])[j] * 0.125f;
    for (int s = 0; s < 128; s++) for (int j = 0; j < 8; j++) SG[s][j] = ksigns_iq2xs[s] >> j & 1 ? -1 : 1;
}
static inline float hs(__m256 v) { __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); a = _mm_add_ps(a, _mm_movehl_ps(a, a)); return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a))); }
// g[n x E] += d[n x CH] * H[CH x E]。Hp は 16列ずつの帯
#ifdef __AVX512F__
static void gemm(int n, const float *d, const float *Hp, float *g, int64_t E) {
    for (int64_t p = 0; p < E; p += 16) {
        const float *h = Hp + p * CH;
        for (int i = 0; i < n; i += 8) {
            const int m = n - i < 8 ? n - i : 8;
            const float *D = d + (size_t) i * CH;
            __m512 a[8];
            for (int r = 0; r < 8; r++) a[r] = _mm512_setzero_ps();
            if (m == 8) {
                for (int k = 0; k < CH; k++) {
                    const __m512 x = _mm512_load_ps(h + 16 * k);
#pragma GCC unroll 8
                    for (int r = 0; r < 8; r++) a[r] = _mm512_fmadd_ps(_mm512_set1_ps(D[r * CH + k]), x, a[r]);
                }
            } else for (int r = 0; r < m; r++) for (int k = 0; k < CH; k++) a[r] = _mm512_fmadd_ps(_mm512_set1_ps(D[r * CH + k]), _mm512_load_ps(h + 16 * k), a[r]);
            for (int r = 0; r < m; r++) { float *q = g + (size_t) (i + r) * E + p; _mm512_storeu_ps(q, _mm512_add_ps(_mm512_loadu_ps(q), a[r])); }
        }
    }
}
#else
static void gemm(int n, const float *d, const float *Hp, float *g, int64_t E) {
    for (int64_t p = 0; p < E; p += 16) {
        const float *h = Hp + p * CH;
        for (int i = 0; i < n; i += 6) {
            const int m = n - i < 6 ? n - i : 6;
            const float *D = d + (size_t) i * CH;
            __m256 a[6][2];
            for (int r = 0; r < 6; r++) a[r][0] = a[r][1] = _mm256_setzero_ps();
            if (m == 6) {
                __m256 a0 = a[0][0], b0 = a0, a1 = a0, b1 = a0, a2 = a0, b2 = a0, a3 = a0, b3 = a0, a4 = a0, b4 = a0, a5 = a0, b5 = a0;
                for (int k = 0; k < CH; k++) {
                    const __m256 x = _mm256_load_ps(h + 16 * k), y = _mm256_load_ps(h + 16 * k + 8);
                    __m256 v;
                    v = _mm256_broadcast_ss(D + k); a0 = _mm256_fmadd_ps(v, x, a0); b0 = _mm256_fmadd_ps(v, y, b0);
                    v = _mm256_broadcast_ss(D + CH + k); a1 = _mm256_fmadd_ps(v, x, a1); b1 = _mm256_fmadd_ps(v, y, b1);
                    v = _mm256_broadcast_ss(D + 2 * CH + k); a2 = _mm256_fmadd_ps(v, x, a2); b2 = _mm256_fmadd_ps(v, y, b2);
                    v = _mm256_broadcast_ss(D + 3 * CH + k); a3 = _mm256_fmadd_ps(v, x, a3); b3 = _mm256_fmadd_ps(v, y, b3);
                    v = _mm256_broadcast_ss(D + 4 * CH + k); a4 = _mm256_fmadd_ps(v, x, a4); b4 = _mm256_fmadd_ps(v, y, b4);
                    v = _mm256_broadcast_ss(D + 5 * CH + k); a5 = _mm256_fmadd_ps(v, x, a5); b5 = _mm256_fmadd_ps(v, y, b5);
                }
                a[0][0] = a0; a[0][1] = b0; a[1][0] = a1; a[1][1] = b1; a[2][0] = a2; a[2][1] = b2; a[3][0] = a3; a[3][1] = b3; a[4][0] = a4; a[4][1] = b4; a[5][0] = a5; a[5][1] = b5;
            } else for (int r = 0; r < m; r++) for (int k = 0; k < CH; k++) {
                const __m256 v = _mm256_broadcast_ss(D + r * CH + k);
                a[r][0] = _mm256_fmadd_ps(v, _mm256_load_ps(h + 16 * k), a[r][0]); a[r][1] = _mm256_fmadd_ps(v, _mm256_load_ps(h + 16 * k + 8), a[r][1]);
            }
            for (int r = 0; r < m; r++) { float *q = g + (size_t) (i + r) * E + p; _mm256_storeu_ps(q, _mm256_add_ps(_mm256_loadu_ps(q), a[r][0])); _mm256_storeu_ps(q + 8, _mm256_add_ps(_mm256_loadu_ps(q + 8), a[r][1])); }
        }
    }
}
#endif
// 8個組: 目標 t と重み h (対角) に対して一番近い符号語。戻り値は番号 (下位8bit=格子、上位7bit=符号)
static inline int find8(const float *t, const float *h, float s, float *o) {
    float p[8], c[8]; int neg = 0, mi = 0; float mv = INFINITY;
    for (int j = 0; j < 8; j++) { const int n = t[j] < 0; neg |= n << j; p[j] = fabsf(t[j]) * h[j]; if (p[j] < mv) { mv = p[j]; mi = j; } }
    if (__builtin_popcount(neg) & 1) { neg ^= 1 << mi; p[mi] = -p[mi]; }
    for (int j = 0; j < 8; j++) { p[j] *= -2 * s; c[j] = h[j] * s * s; }
#ifdef __AVX512F__
    __m512 best = _mm512_set1_ps(INFINITY), P[8], C[8]; __m512i bi = _mm512_setzero_si512(), ix = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for (int j = 0; j < 8; j++) { P[j] = _mm512_set1_ps(p[j]); C[j] = _mm512_set1_ps(c[j]); }
    for (int g = 0; g < 256; g += 16) {
        __m512 e = _mm512_setzero_ps();
#pragma GCC unroll 8
        for (int j = 0; j < 8; j++) { const __m512 v = _mm512_load_ps(GR[j] + g); e = _mm512_fmadd_ps(v, _mm512_fmadd_ps(v, C[j], P[j]), e); }
        const __mmask16 m = _mm512_cmp_ps_mask(e, best, _CMP_LT_OQ);
        best = _mm512_mask_mov_ps(best, m, e); bi = _mm512_mask_mov_epi32(bi, m, ix); ix = _mm512_add_epi32(ix, _mm512_set1_epi32(16));
    }
    const int z = __builtin_ctz(_mm512_cmp_ps_mask(best, _mm512_set1_ps(_mm512_reduce_min_ps(best)), _CMP_EQ_OQ) | 1 << 16) & 15; int k[16]; _mm512_storeu_si512(k, bi);
#else
    __m256 best = _mm256_set1_ps(INFINITY); __m256i bi = _mm256_setzero_si256(); __m256i ix = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256 P[8], C[8];
    for (int j = 0; j < 8; j++) { P[j] = _mm256_set1_ps(p[j]); C[j] = _mm256_set1_ps(c[j]); }
    for (int g = 0; g < 256; g += 8) {
        __m256 e = _mm256_setzero_ps();
#pragma GCC unroll 8
        for (int j = 0; j < 8; j++) { const __m256 v = _mm256_load_ps(GR[j] + g); e = _mm256_fmadd_ps(v, _mm256_fmadd_ps(v, C[j], P[j]), e); }  // v*(v*c+p)
        const __m256 m = _mm256_cmp_ps(e, best, _CMP_LT_OQ);
        best = _mm256_blendv_ps(best, e, m); bi = _mm256_blendv_epi8(bi, ix, _mm256_castps_si256(m));
        ix = _mm256_add_epi32(ix, _mm256_set1_epi32(8));
    }
    float b[8]; int k[8]; _mm256_storeu_ps(b, best); _mm256_storeu_si256((__m256i *) k, bi);
    int z = 0; for (int j = 1; j < 8; j++) if (b[j] < b[z]) z = j;
#endif
    const int g = k[z], sg = neg & 127;
    for (int j = 0; j < 8; j++) o[j] = s * GR[j][g] * SG[sg][j];
    return g | sg << 8;
}
typedef struct { const float *W; const float *Hp, *Hd; block_iq2_xxs *q; int64_t R, E; int sweeps; double *st; atomic_int next; pthread_mutex_t mu; } job;
#define BT 48
static void *work(void *a) {
    job *J = a; const int64_t E = J->E; const int nc = (int) (E / CH);
    float *r = aligned_alloc(64, BT * E * 4), *g = aligned_alloc(64, BT * E * 4), *dl = aligned_alloc(64, BT * CH * 4);
    double st[64] = { 0 };
    for (int b0; (b0 = atomic_fetch_add(&J->next, 1) * BT) < J->R; ) {
        const int n = J->R - b0 < BT ? (int) (J->R - b0) : BT;
        for (int i = 0; i < n; i++) for (int64_t c = 0; c < nc; c++) {  // いまの量子化とのずれ
            const block_iq2_xxs *b = J->q + (b0 + i) * nc + c; const float d = _cvtsh_ss(b->d), *w = J->W + (b0 + i) * E + c * CH; float *o = r + i * E + c * CH;
            for (int k = 0; k < 8; k++) { uint32_t u[2]; memcpy(u, b->qs + 4 * k, 8); const float s = d * (2 * (u[1] >> 28) + 1); for (int l = 0; l < 4; l++) for (int j = 0; j < 8; j++) o[k * 32 + l * 8 + j] = s * GR[j][u[0] >> 8 * l & 255] * SG[u[1] >> 7 * l & 127][j] - w[k * 32 + l * 8 + j]; }
        }
        memset(g, 0, (size_t) n * E * 4);
        for (int c = 0; c < nc; c++) { for (int i = 0; i < n; i++) memcpy(dl + i * CH, r + i * E + c * CH, CH * 4); gemm(n, dl, J->Hp + (size_t) c * CH * E, g, E); }
        for (int sw = 0; sw <= J->sweeps; sw++) {
            double s = 0;
            for (int i = 0; i < n; i++) { __m256 v = _mm256_setzero_ps(); for (int64_t e = 0; e < E; e += 8) v = _mm256_fmadd_ps(_mm256_load_ps(r + i * E + e), _mm256_load_ps(g + i * E + e), v); s += hs(v); }
            st[sw] += s;
            if (sw == J->sweeps) break;
            for (int c = 0; c < nc; c++) {
                const float *Hd = J->Hd + (size_t) c * CH * CH;
                for (int i = 0; i < n; i++) {
                    float *rr = r + i * E + c * CH, *D = dl + i * CH, gg[CH] __attribute__((aligned(64)));
                    memcpy(gg, g + i * E + c * CH, sizeof gg); memset(D, 0, CH * 4);
                    block_iq2_xxs *b = J->q + (b0 + i) * nc + c; const float d = _cvtsh_ss(b->d);
                    for (int k = 0; k < 8; k++) {
                        uint32_t u[2]; memcpy(u, b->qs + 4 * k, 8);
                        const int o = k * 32, ls = (int) (u[1] >> 28); const float *w = J->W + (b0 + i) * E + c * CH + o;
                        float bj = -1e-12f, bd[32]; uint32_t bu[2] = { 0 }; int any = 0;
                        for (int q = ls - 1; q <= ls + 1; q++) {
                            if (q < 0 || q > 15) continue;
                            const float s = d * (2 * q + 1); if (s <= 0) continue;
                            float lg[32] __attribute__((aligned(32))), dd[32]; double dj = 0; uint32_t nu[2] = { 0, (uint32_t) q << 28 };
                            memcpy(lg, gg + o, sizeof lg);
                            for (int l = 0; l < 4; l++) {
                                float t[8], h[8], v[8]; const int f = o + l * 8;
                                for (int j = 0; j < 8; j++) { h[j] = Hd[(f + j) * CH + f + j]; t[j] = w[l * 8 + j] + rr[f + j] - lg[l * 8 + j] / h[j]; }
                                const int code = find8(t, h, s, v);
                                nu[0] |= (uint32_t) (code & 255) << 8 * l; nu[1] |= (uint32_t) (code >> 8) << 7 * l;
                                for (int j = 0; j < 8; j++) {
                                    const float x = v[j] - w[l * 8 + j] - rr[f + j]; dd[l * 8 + j] = x;
                                    const __m256 X = _mm256_set1_ps(x); const float *hh = Hd + (f + j) * CH + o;
                                    dj += x * (2 * lg[l * 8 + j] + x * h[j]);
                                    for (int e = 0; e < 32; e += 8) _mm256_store_ps(lg + e, _mm256_fmadd_ps(X, _mm256_loadu_ps(hh + e), _mm256_load_ps(lg + e)));
                                }
                            }
                            if (dj < bj) { bj = (float) dj; memcpy(bd, dd, sizeof dd); memcpy(bu, nu, 8); any = 1; }
                        }
                        if (!any) continue;
                        memcpy(b->qs + 4 * k, bu, 8);
                        for (int j = 0; j < 32; j++) {
                            if (bd[j] == 0) continue;
                            rr[o + j] += bd[j]; D[o + j] += bd[j];
                            const __m256 X = _mm256_set1_ps(bd[j]); const float *hh = Hd + (o + j) * CH;
                            for (int e = 0; e < CH; e += 8) _mm256_store_ps(gg + e, _mm256_fmadd_ps(X, _mm256_loadu_ps(hh + e), _mm256_load_ps(gg + e)));
                        }
                    }
                }
                gemm(n, dl, J->Hp + (size_t) c * CH * E, g, E);
            }
        }
    }
    pthread_mutex_lock(&J->mu); for (int i = 0; i <= J->sweeps; i++) J->st[i] += st[i]; pthread_mutex_unlock(&J->mu);
    free(r); free(g); free(dl); return NULL;
}
// Hp: H を (CH行ごと → 16列の帯) に並べたもの、Hd: 対角の CH x CH
void pack(const float *H, int64_t E, float *Hp, float *Hd) {
    for (int64_t c = 0; c < E / CH; c++) {
        for (int64_t p = 0; p < E; p += 16) for (int k = 0; k < CH; k++) memcpy(Hp + c * CH * E + p * CH + 16 * k, H + (c * CH + k) * E + p, 64);
        for (int k = 0; k < CH; k++) memcpy(Hd + (c * CH + k) * CH, H + (c * CH + k) * E + c * CH, CH * 4);
    }
}
void tune(const float *W, const float *Hp, const float *Hd, void *q, int64_t R, int64_t E, int sweeps, int nt, double *st) {
    init(); job J = { W, Hp, Hd, q, R, E, sweeps, st, 0, PTHREAD_MUTEX_INITIALIZER };
    pthread_t t[64]; for (int i = 0; i < nt; i++) pthread_create(t + i, NULL, work, &J); for (int i = 0; i < nt; i++) pthread_join(t[i], NULL);
}
