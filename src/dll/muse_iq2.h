// IQ2_XXS を速くほどく処理 (AVX2 + AVX-VNNI)。整数部分は ggml の vec_dot と同じ値になる。
#pragma once
#ifdef MUSE_GEMM
#if defined(__AVXVNNI__)
#define DPW(a, b, c) _mm256_dpwssd_avx_epi32(a, b, c)
#else
#define DPW(a, b, c) _mm256_dpwssd_epi32(a, b, c)
#endif
#define MI_G2(p) _mm_loadh_pd(_mm_load_sd((const double *) (grid + (p)[0])), (const double *) (grid + (p)[1]))
#define MI_GRID(p) _mm256_castpd_si256(_mm256_insertf128_pd(_mm256_castpd128_pd256(MI_G2(p)), MI_G2((p) + 2), 1))

// 1ブロック分の符号 (256ビット) と倍率 (8個、16ビット2つ組) を一度に取り出す
static inline __attribute__((always_inline)) void mi_head(const block_iq2_xxs *x, uint32_t *sg, uint32_t *ls) {
    const __m256i a = _mm256_loadu_si256((const __m256i *) x->qs), b = _mm256_loadu_si256((const __m256i *) (x->qs + 16));
    const __m256i s = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), 0xdd)), 0xd8);
    __m256i t = _mm256_and_si256(s, _mm256_set1_epi32(0x7f));
    t = _mm256_or_si256(t, _mm256_and_si256(_mm256_slli_epi32(s, 1), _mm256_set1_epi32(0x7f00)));
    t = _mm256_or_si256(t, _mm256_and_si256(_mm256_slli_epi32(s, 2), _mm256_set1_epi32(0x7f0000)));
    t = _mm256_or_si256(t, _mm256_and_si256(_mm256_slli_epi32(s, 3), _mm256_set1_epi32(0x7f000000)));
    // 8ビット目は残り7ビットの偶奇
    const __m256i m4 = _mm256_set1_epi8(15);
    const __m256i T = _mm256_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0, 0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0);
    const __m256i p = _mm256_xor_si256(_mm256_shuffle_epi8(T, _mm256_and_si256(t, m4)), _mm256_shuffle_epi8(T, _mm256_and_si256(_mm256_srli_epi16(t, 4), m4)));
    _mm256_store_si256((__m256i *) sg, _mm256_or_si256(t, p));
    const __m256i l = _mm256_add_epi32(_mm256_slli_epi32(_mm256_srli_epi32(s, 28), 1), _mm256_set1_epi32(1));
    _mm256_store_si256((__m256i *) ls, _mm256_or_si256(l, _mm256_slli_epi32(l, 16)));
}
// 符号ビット4バイトを、+1/-1 の32バイトに広げる
static inline __attribute__((always_inline)) __m256i mi_sign(const uint32_t *sg) {
    const __m256i sh = _mm256_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3);
    const __m256i bt = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    const __m256i v = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) *sg), sh), bt);
    return _mm256_or_si256(_mm256_cmpeq_epi8(v, bt), _mm256_set1_epi8(1));
}

static inline float mi_dot1(int nb, const block_iq2_xxs *x, const block_q8_K *y, const uint64_t *grid) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; i++) {
        uint32_t sg[8] __attribute__((aligned(32))), ls[8] __attribute__((aligned(32)));
        mi_head(x + i, sg, ls);
        const uint8_t *g = (const uint8_t *) x[i].qs;
        const __m256i *q = (const __m256i *) y[i].qs;
        __m256i s0 = _mm256_setzero_si256(), s1 = s0;
#pragma GCC unroll 4
        for (int k = 0; k < 8; k += 2) {
            const __m256i a = _mm256_maddubs_epi16(MI_GRID(g + 8 * k), _mm256_sign_epi8(_mm256_loadu_si256(q + k), mi_sign(sg + k)));
            const __m256i b = _mm256_maddubs_epi16(MI_GRID(g + 8 * k + 8), _mm256_sign_epi8(_mm256_loadu_si256(q + k + 1), mi_sign(sg + k + 1)));
            s0 = DPW(s0, a, _mm256_set1_epi32((int) ls[k]));
            s1 = DPW(s1, b, _mm256_set1_epi32((int) ls[k + 1]));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(mg_half(x[i].d) * y[i].d), _mm256_cvtepi32_ps(_mm256_add_epi32(s0, s1)), acc);
    }
    return 0.125f * mg_hsum(acc);
}

// ---- 複数トークン: 符号つきの値に43を足して一度だけほどき、使い回す ----
typedef struct { uint8_t w[MG_C * 256]; int16_t ls[MG_C][16]; float d[MG_C]; } __attribute__((aligned(64))) mi_row;

static inline void mi_unpack(const block_iq2_xxs *x, int nb, mi_row *r, const uint64_t *grid) {
    for (int i = 0; i < nb; i++) {
        uint32_t sg[8] __attribute__((aligned(32)));
        mi_head(x + i, sg, (uint32_t *) r->ls[i]);
        r->d[i] = 0.125f * mg_half(x[i].d);
        const uint8_t *g = (const uint8_t *) x[i].qs;
        for (int k = 0; k < 8; k++)
            _mm256_store_si256((__m256i *) (r->w + i * 256 + k * 32),
                               _mm256_add_epi8(_mm256_sign_epi8(MI_GRID(g + 8 * k), mi_sign(sg + k)), _mm256_set1_epi8(43)));
    }
}
static inline __attribute__((always_inline)) void mi_dotn(const mi_row *r, int nb, const int NT, const block_q8_K *const *y, float *out) {
    __m256 acc[4];
    for (int t = 0; t < NT; t++) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; i++) {
        const __m256i *w = (const __m256i *) (r->w + i * 256);
        const uint32_t *ls = (const uint32_t *) r->ls[i];
        const __m256i l = _mm256_load_si256((const __m256i *) ls);
#pragma GCC unroll 4
        for (int t = 0; t < NT; t++) {
            const __m256i *q = (const __m256i *) y[t][i].qs;
            __m256i a = _mm256_setzero_si256(), b = a;
#pragma GCC unroll 4
            for (int k = 0; k < 8; k += 2) {
                a = DPW(a, _mm256_maddubs_epi16(w[k], _mm256_loadu_si256(q + k)), _mm256_set1_epi32((int) ls[k]));
                b = DPW(b, _mm256_maddubs_epi16(w[k + 1], _mm256_loadu_si256(q + k + 1)), _mm256_set1_epi32((int) ls[k + 1]));
            }
            // 足した43の分を引く: 43 * Σ 倍率 * 合計
            const __m256i c = _mm256_mullo_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *) y[t][i].bsums), l), _mm256_set1_epi32(43));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(y[t][i].d * r->d[i]), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_add_epi32(a, b), c)), acc[t]);
        }
    }
    for (int t = 0; t < NT; t++) out[t] = mg_hsum(acc[t]);
}
static void muse_iq2(int n, const char *x, size_t bx, int nr, const char *y, size_t by, int nc, char *dst, size_t bd, const uint64_t *grid) {
    const int nb = n / 256;
    if (nc == 1) {
        for (int i = 0; i < nr; i++) {
            ((float *) dst)[i] = mi_dot1(nb, (const block_iq2_xxs *) (x + i * bx), (const block_q8_K *) y, grid);
        }
        return;
    }
    mi_row R[MG_R];
    for (int i = 0; i < nr; i += MG_R) {
        const int m = nr - i < MG_R ? nr - i : MG_R;
        for (int c = 0; c < nb; c += MG_C) {
            const int cb = nb - c < MG_C ? nb - c : MG_C;
            for (int r = 0; r < m; r++) mi_unpack((const block_iq2_xxs *) (x + (i + r) * bx) + c, cb, &R[r], grid);
            for (int t = 0; t < nc; t += 4) {
                const int k = nc - t < 4 ? nc - t : 4;
                const block_q8_K *p[4];
                for (int j = 0; j < k; j++) p[j] = (const block_q8_K *) (y + (t + j) * by) + c;
                for (int r = 0; r < m; r++) {
                    float o[4];
#define C(N) case N: mi_dotn(&R[r], cb, N, p, o); break;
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
