// Q2_K / Q3_K の重みを1行ずつ一度だけほどき、複数トークン分の内積をまとめて計算する (AVX2 + AVX-VNNI)。
// 整数部分の計算は ggml の vec_dot と厳密に同じ値になる。
#pragma once
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#if defined(__AVXVNNI__)
#define DP(a, b, c) _mm256_dpbusd_avx_epi32(a, b, c)
#define MUSE_GEMM 1
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define DP(a, b, c) _mm256_dpbusd_epi32(a, b, c)
#define MUSE_GEMM 1
#endif
#ifdef MUSE_GEMM
#define MG_OFF 124  // Q3_K: (q-4)*ls は -124..128 なので 124 を足すと u8 に収まる
#define MG_NB 13    // 一度にほどくブロック数の上限

typedef struct {
    uint8_t w[MG_NB * 256];
    int16_t mins[MG_NB][16];
    float d[MG_NB], dm[MG_NB];
} __attribute__((aligned(64))) mg_row;

static inline float mg_half(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }

// 16個ごとの倍率 (バイト列) を、32バイトぶんの16ビット倍率に広げる
static inline __m256i mg_sc(const int8_t *s) {
    return _mm256_set_m128i(_mm_set1_epi16(s[1]), _mm_set1_epi16(s[0]));
}

static inline void mg_unpack_q2(const block_q2_K *x, int nb, mg_row *r) {
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(15);
    for (int i = 0; i < nb; i++) {
        const __m128i sm = _mm_loadu_si128((const __m128i *) x[i].scales);
        int8_t ls[16];
        _mm_storeu_si128((__m128i *) ls, _mm_and_si128(sm, m4));
        _mm256_store_si256((__m256i *) r->mins[i], _mm256_cvtepi8_epi16(_mm_and_si128(_mm_srli_epi16(sm, 4), m4)));
        r->d[i] = mg_half(x[i].d);
        r->dm[i] = mg_half(x[i].dmin);
        for (int j = 0; j < 2; j++) {
            const __m256i q = _mm256_loadu_si256((const __m256i *) (x[i].qs + 32 * j));
            const __m256i v[4] = { q, _mm256_srli_epi16(q, 2), _mm256_srli_epi16(q, 4), _mm256_srli_epi16(q, 6) };
            for (int k = 0; k < 4; k++) {
                const int b = j * 4 + k;
                _mm256_store_si256((__m256i *) (r->w + i * 256 + b * 32),
                                   _mm256_mullo_epi16(_mm256_and_si256(v[k], m3), mg_sc(ls + 2 * b)));
            }
        }
    }
}

static inline void mg_unpack_q3(const block_q3_K *x, int nb, mg_row *r) {
    const __m256i m3 = _mm256_set1_epi8(3), m4 = _mm256_set1_epi8(4), lo = _mm256_set1_epi16(0xff);
    for (int i = 0; i < nb; i++) {
        int8_t ls[16];
        const uint8_t *s = x[i].scales;
        for (int j = 0; j < 8; j++) {
            ls[j] = (s[j] & 15) | (((s[8 + j % 4] >> (2 * (j / 4))) & 3) << 4);
            ls[j + 8] = (s[j] >> 4) | (((s[8 + j % 4] >> (2 * (j / 4 + 2))) & 3) << 4);
        }
        r->d[i] = mg_half(x[i].d);
        __m256i h = _mm256_loadu_si256((const __m256i *) x[i].hmask);
        for (int j = 0; j < 2; j++) {
            __m256i q = _mm256_loadu_si256((const __m256i *) (x[i].qs + 32 * j));
            for (int k = 0; k < 4; k++) {
                const int b = j * 4 + k;
                int8_t t[2] = { (int8_t) (ls[2 * b] - 32), (int8_t) (ls[2 * b + 1] - 32) };
                const __m256i sc = mg_sc(t);
                const __m256i bit = _mm256_slli_epi16(_mm256_and_si256(h, _mm256_set1_epi8(1)), 2);
                const __m256i u = _mm256_or_si256(_mm256_and_si256(q, m3), _mm256_and_si256(bit, m4));  // 0..7
                const __m256i pl = _mm256_and_si256(_mm256_mullo_epi16(_mm256_and_si256(u, lo), sc), lo);
                const __m256i ph = _mm256_mullo_epi16(_mm256_andnot_si256(lo, u), sc);
                const __m256i of = _mm256_set_m128i(_mm_set1_epi8((char) (MG_OFF - 4 * t[1])), _mm_set1_epi8((char) (MG_OFF - 4 * t[0])));
                _mm256_store_si256((__m256i *) (r->w + i * 256 + b * 32), _mm256_add_epi8(_mm256_or_si256(pl, ph), of));
                q = _mm256_srli_epi16(q, 2);
                h = _mm256_srli_epi16(h, 1);
            }
        }
    }
}

static inline float mg_hsum(__m256 a) {
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    return _mm_cvtss_f32(_mm_add_ss(x, _mm_movehdup_ps(x)));
}

// NT トークン分 (1..4) の内積。NT は定数で呼び、コンパイラに展開させる
static inline __attribute__((always_inline)) void mg_dot(const mg_row *r, int nb, const int q3, const int NT,
                                                         const block_q8_K *const *y, float *out) {
    __m256 acc[4];
    for (int t = 0; t < NT; t++) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const __m256i *w = (const __m256i *) (r->w + i * 256);
        __m256i a[4], b[4];
        for (int t = 0; t < NT; t++) a[t] = b[t] = _mm256_setzero_si256();
#pragma GCC unroll 4
        for (int k = 0; k < 8; k += 2) {
            const __m256i w0 = _mm256_load_si256(w + k), w1 = _mm256_load_si256(w + k + 1);
#pragma GCC unroll 4
            for (int t = 0; t < NT; t++) {
                a[t] = DP(a[t], w0, _mm256_loadu_si256((const __m256i *) y[t][i].qs + k));
                b[t] = DP(b[t], w1, _mm256_loadu_si256((const __m256i *) y[t][i].qs + k + 1));
            }
        }
#pragma GCC unroll 4
        for (int t = 0; t < NT; t++) {
            const __m256i bs = _mm256_loadu_si256((const __m256i *) y[t][i].bsums);
            __m256i s = _mm256_add_epi32(a[t], b[t]);
            if (q3) {
                s = _mm256_sub_epi32(s, _mm256_madd_epi16(bs, _mm256_set1_epi16(MG_OFF)));
            } else {
                const __m256i m = _mm256_madd_epi16(bs, _mm256_load_si256((const __m256i *) r->mins[i]));
                acc[t] = _mm256_fnmadd_ps(_mm256_set1_ps(y[t][i].d * r->dm[i]), _mm256_cvtepi32_ps(m), acc[t]);
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(y[t][i].d * r->d[i]), _mm256_cvtepi32_ps(s), acc[t]);
        }
    }
    for (int t = 0; t < NT; t++) out[t] = mg_hsum(acc[t]);
}

#define MG_R 4    // 一度にほどく行数
#define MG_C 13   // 一度に見るブロック数 (ほどいた重み13KB + 4トークン15KB がL1に収まる)

// x: nr行 (bx バイトおき)、y: nc トークン (by バイトおき)、dst[r + t*(bd/4)]
static void muse_gemm(int q3, int n, const char *x, size_t bx, int nr, const char *y, size_t by, int nc, char *dst, size_t bd) {
    mg_row R[MG_R];
    const int nb = n / 256;
    const size_t xs = q3 ? sizeof(block_q3_K) : sizeof(block_q2_K);
    for (int i = 0; i < nr; i += MG_R) {
        const int m = nr - i < MG_R ? nr - i : MG_R;
        for (int c = 0; c < nb; c += MG_C) {
            const int cb = nb - c < MG_C ? nb - c : MG_C;
            for (int r = 0; r < m; r++) {
                const char *p = x + (i + r) * bx + c * xs;
                for (size_t z = 0; z < cb * xs; z += 64) _mm_prefetch(p + MG_R * bx + z, _MM_HINT_T1);
                if (q3) mg_unpack_q3((const block_q3_K *) p, cb, &R[r]);
                else mg_unpack_q2((const block_q2_K *) p, cb, &R[r]);
            }
            for (int t = 0; t < nc; t += 4) {
                const int k = nc - t < 4 ? nc - t : 4;
                const block_q8_K *p[4];
                for (int j = 0; j < k; j++) p[j] = (const block_q8_K *) (y + (t + j) * by) + c;
                for (int r = 0; r < m; r++) {
                    float o[4];
#define C(N) case N: if (q3) mg_dot(&R[r], cb, 1, N, p, o); else mg_dot(&R[r], cb, 0, N, p, o); break;
                    switch (k) { C(1) C(2) C(3) C(4) }
#undef C
                    for (int j = 0; j < k; j++) {
                        float *d = (float *) (dst + (t + j) * bd) + i + r;
                        *d = c ? *d + o[j] : o[j];
                    }
                }
            }
        }
    }
}
#endif
