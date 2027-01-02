#include "muse_ffn.h"
#ifdef GGML_USE_OPENMP
#include <omp.h>
#else  // OpenMP なしで作る版 (「清書」つき。手のあいたスレッドを使い回すため)
static inline int omp_get_num_threads(void) { return 1; }
static inline int omp_get_thread_num(void) { return 0; }
#endif
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "quants.h"
#include "vec.h"
#include <immintrin.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#if defined(__AVXVNNI__)
#define MF_DP(a, b, c) _mm256_dpbusd_avx_epi32(a, b, c)
#define MUSE_FFN 1
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define MF_DP(a, b, c) _mm256_dpbusd_epi32(a, b, c)
#define MUSE_FFN 1
#endif
#endif

#ifdef MUSE_FFN
#define MF_LAYERS 64
#define MF_THREADS 64
#define MF_CHUNK 64
#define MF_NT 32
#define MF_GROUP 16

// ファイルの形: 見出し → 層ごとに
//   float: 入力倍率 E, 出力倍率 E, 重要度 F, up倍率 F, down倍率 F, しきい値 16, 絞り込み用 (平均の行 E, 入力倍率 E, 行の倍率 F, ずれ F, ばらつき F),
//          Pの倍率 R, 割合ごとに (平均 F, 定数 E, Mの倍率 R)
//   int8:  P (R x E), 割合ごとに M (R x E)
//   4096境界から ゲートの1bit版 (F x E bit) → (up行, down行) x F
// 手順: 1bit版でゲートを見積もる → 大きくなりそうな部品だけ正確なゲートを計算 → 本当に大きいものだけ up/down を計算
// 選ばなかった部品の分は、P で R 個の数に縮めた入力から M で見積もって足す
typedef struct { char magic[8]; uint32_t n_layer, n_embd, n_ff, n_thr; float frac[16]; struct { uint32_t il, rank; uint64_t off; } l[MF_LAYERS]; } mf_head;
typedef struct { const float *xin, *out, *con, *mean, *tu, *td, *ps, *ms, *mu, *cr, *ts; float *gt, *tau; int rank, D; const int32_t *idx; const int8_t *P, *M; const uint8_t *rows, *bits; const char *gate; const float *pin, *mc, *ps4, *ms4; const uint8_t *P4, *M4; int r4; } mf_layer;

static struct {
    int E, F, k;
    mf_layer l[MF_LAYERS];
    float *y;           // スレッドごとの足し込み先
    float corr[MF_THREADS][MF_NT];
    float part[MF_THREADS][3];  // 準備を分担したときの、入力の合計と平均行との内積
    int8_t *xq, *xq2, *lut; float *xs, *xs2, *sk, *z, off[MF_NT], off2[MF_NT], base[MF_NT]; char *q8k; size_t qs;
    int max_nt, pre;    // まとめて計算する上限、先読みするスレッド数
    atomic_int chunk;
    int64_t t0, t1, last, gap, ngap, calls[2], tokens[2], used[MF_THREADS][8], us[2];
    const char *log;
} S;
static int mf_state;  // 0=未確認 1=使える -1=使わない

// 追い出されないメモリを確保する (固定できなくても、そのまま使う)
static uint8_t *mf_alloc(size_t n) {
#ifdef _WIN32
    uint8_t *p = (uint8_t *) VirtualAlloc(NULL, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    SIZE_T lo = 0, hi = 0;
    if (!p) return NULL;
    GetProcessWorkingSetSize(GetCurrentProcess(), &lo, &hi);
    SetProcessWorkingSetSize(GetCurrentProcess(), lo + n + ((SIZE_T) 16 << 20), hi + n + ((SIZE_T) 32 << 20));
    if (!VirtualLock(p, n)) fprintf(stderr, "muse: %zu MB を固定できませんでした\n", n >> 20);
    return p;
#else
    return (uint8_t *) ggml_aligned_malloc(n);
#endif
}

// モデル本体の重みは、mmap のままだと必要な行を毎回SSDから読むことがあるので、写しを持つ
static const char *mf_copy(const struct ggml_tensor *w) {
    char *p = (char *) mf_alloc(ggml_nbytes(w));
    if (!p) return (const char *) w->data;
    memcpy(p, w->data, ggml_nbytes(w));
    return p;
}

static const uint8_t *mf_map(const char *path, size_t *size) {
#ifdef _WIN32
    // mmap だとメモリが足りないときに追い出されやすいので、自分のメモリに読み込んで固定する
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (f == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER n;
    GetFileSizeEx(f, &n);
    uint8_t *p = mf_alloc((size_t) n.QuadPart);
    for (int64_t at = 0; p && at < n.QuadPart; ) {
        DWORD got = 0;
        const DWORD want = (DWORD) MIN((int64_t) 1 << 26, n.QuadPart - at);
        if (!ReadFile(f, p + at, want, &got, NULL) || got == 0) { VirtualFree(p, 0, MEM_RELEASE); p = NULL; }
        at += got;
    }
    CloseHandle(f);
    if (!p) return NULL;
    *size = (size_t) n.QuadPart;
    return p;
#else
    int f = open(path, O_RDONLY);
    struct stat st;
    if (f < 0) return NULL;
    if (fstat(f, &st)) { close(f); return NULL; }
    const uint8_t *p = (const uint8_t *) mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, f, 0);
    close(f);
    *size = st.st_size;
    return p == MAP_FAILED ? NULL : p;
#endif
}

// 1bit版で使う列を層ごとにしぼる。<補助ファイル名>.cols に、使う列の番号と、その列だけで見積もったときの倍率・ずれ・ばらつきが入っている
// 形: "MUSECOL1", 層数, E, F, 0 → 層ごとに 層番号, D, int32 番号 D, float 行の倍率 F, ずれ F, ばらつき F
// "MUSECOL2" なら、そのあとに 平均の行 E, 列の倍率 D, 1bit版 (F x D bit、もとの 1bit版と同じ並び)。符号だけでなく、誤差を打ち消し合うように選んだもの (src/pc/glimmer_gate.py)
static int mf_cols(const char *path, float margin) {
    char name[1024];
    const char *other = getenv("MUSE_FFN_COLS");
    if (other && *other) snprintf(name, sizeof name, "%s", other);
    else snprintf(name, sizeof name, "%s.cols", path);
    FILE *f = fopen(name, "rb");
    uint32_t h[6];
    if (!f) { if (other && *other) fprintf(stderr, "muse_ffn: %s を開けません\n", name); return 0; }
    int n = 0;
    const int ok = fread(h, 4, 6, f) == 6, v2 = ok && !memcmp(h, "MUSECOL2", 8);
    if (ok && (v2 || !memcmp(h, "MUSECOL1", 8)) && (int) h[3] == S.E && (int) h[4] == S.F) for (uint32_t i = 0; i < h[2]; i++) {
        uint32_t m[2];
        const int F = S.F, E = S.E;
        if (fread(m, 4, 2, f) != 2 || m[0] >= MF_LAYERS || !S.l[m[0]].rows || m[1] % (8 * 64) || m[1] == 0 || (int) m[1] > E) break;
        mf_layer *l = &S.l[m[0]];
        const int D = (int) m[1];
        int32_t *idx = (int32_t *) malloc(D * 4);
        float *q = (float *) ggml_aligned_malloc((size_t) (3 * F + D + E) * 4), *cr = q + 3 * F, *mu = cr + D;
        uint8_t *B = mf_alloc((size_t) D * F / 8);
        if (!idx || !q || !B || fread(idx, 4, D, f) != (size_t) D || fread(q, 4, 3 * F, f) != (size_t) 3 * F) break;
        for (int e = 0; e < D; e++) { if (idx[e] < 0 || idx[e] >= E) { fclose(f); return n; } cr[e] = l->cr[idx[e]]; }
        if (v2) { if (fread(mu, 4, E, f) != (size_t) E || fread(cr, 4, D, f) != (size_t) D || fread(B, 1, (size_t) D * F / 8, f) != (size_t) D * F / 8) break; l->mu = mu; }
        else for (int b = 0; b < F / 32; b++) {
            const uint8_t *s = l->bits + (size_t) b * E * 4;
            uint8_t *o = B + (size_t) b * D * 4;
            for (int e = 0; e < D; e += 8, o += 32) {
                __m256i v = _mm256_setzero_si256();
                for (int k = 0; k < 8; k++) {
                    const int c = idx[e + k];
                    const __m256i bit = _mm256_set1_epi8((char) (1 << (c % 8)));
                    const __m256i on = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_loadu_si256((const __m256i *) (s + c / 8 * 32)), bit), bit);
                    v = _mm256_or_si256(v, _mm256_and_si256(on, _mm256_set1_epi8((char) (1 << k))));
                }
                _mm256_storeu_si256((__m256i *) o, v);
            }
        }
        for (int j = 0; j < F; j++) l->tau[j] = (l->gt[j] - q[F + j] - margin * q[2 * F + j]) / q[j];
        l->ts = q; l->cr = cr; l->idx = idx; l->D = D; l->bits = B;
        n++;
    }
    fclose(f);
    fprintf(stderr, "muse_ffn: %d層で、1bit版の列をしぼります%s\n", n, v2 ? " (作り直したもの)" : "");
    return n;
}

// 選ばなかった分の見積もりを、作り直したもの (<補助ファイル名>.fix。MUSE_FFN_FIX があればそのファイル) に差しかえる
// 形: "MUSEFIX2", 層数, E, F, 0 → 層ごとに 層番号, R, float 出力倍率 E, 定数 E, Mの倍率 R, Pの倍率 R, int8 M (R x E), P (R x E)
// 混ぜた形 "MUSEFIX5" (効きの大きい K 行だけ 8bit、残りの R 行は 4bit): 層ごとに 層番号, K, R, 0, float 出力倍率 E, 定数 E, 4bitのPの列の倍率 E, 4bitのMの列の倍率 E,
//   8bitの Mの倍率 K, Pの倍率 K, 4bitの Mの倍率 R, Pの倍率 R, int8 M (K x E), P (K x E), 4bit M (R x E/2), P (R x E/2)
//   4bitの並びは up/down の行と同じ (64個ごとに、前の32個が下の4bit、後ろの32個が上の4bit、値+8)
// 前の形 "MUSEFIX1" には Pの倍率 と P がない (もとの P を使う)
static int mf_fix(const char *path) {
    char name[1024];
    const char *other = getenv("MUSE_FFN_FIX");
    if (other && *other) snprintf(name, sizeof name, "%s", other);
    else snprintf(name, sizeof name, "%s.fix", path);
    FILE *f = fopen(name, "rb");
    uint32_t h[6];
    int n = 0;
    if (!f) { fprintf(stderr, "muse_ffn: %s を開けません。もとの見積もりを使います\n", name); return 0; }
    const int ok = fread(h, 4, 6, f) == 6 && !memcmp(h, "MUSEFIX", 7) && (int) h[3] == S.E && (int) h[4] == S.F, v5 = ok && ((const char *) h)[7] == '5', v2 = v5 || (ok && ((const char *) h)[7] == '2');
    if (ok) for (uint32_t i = 0; i < h[2]; i++) {
        uint32_t m[4] = { 0 };
        if (fread(m, 4, v5 ? 4 : 2, f) != (v5 ? 4 : 2) || m[0] >= MF_LAYERS || !S.l[m[0]].rows || m[1] == 0 || m[1] > 4096 || m[2] % MF_GROUP || m[2] > 8192 || (!v2 && (int) m[1] != S.l[m[0]].rank)) break;
        mf_layer *l = &S.l[m[0]];
        const size_t E = S.E, R = m[1], R4 = m[2], nf = (v5 ? 4 : 2) * E + (v2 ? 2 : 1) * R + 2 * R4, all = nf * 4 + (v2 ? 2 : 1) * R * E + R4 * E;
        float *q = (float *) mf_alloc(all);
        if (!q || fread(q, 1, all, f) != all) break;
        l->out = q; l->con = q + E; l->ms = q + 2 * E; l->M = (const int8_t *) (q + nf);
        if (v5) {
            l->pin = q + 2 * E; l->mc = q + 3 * E; l->ms = q + 4 * E; l->ps = l->ms + R; l->P = l->M + R * E; l->rank = (int) R;
            l->ms4 = l->ps + R; l->ps4 = l->ms4 + R4; l->M4 = (const uint8_t *) (l->P + R * E); l->P4 = l->M4 + R4 * E / 2; l->r4 = (int) R4;
        }
        else if (v2) { l->ps = l->ms + R; l->P = l->M + R * E; l->rank = (int) R; }
        n++;
    }
    fclose(f);
    fprintf(stderr, "muse_ffn: %d層で、作り直した見積もりを使います\n", n);
    return n;
}

static int mf_init(void) {
    const char *path = getenv("MUSE_FFN"), *keep = getenv("MUSE_FFN_KEEP");
    size_t size = 0;
    if (!path || !*path) return -1;
    const uint8_t *b = mf_map(path, &size);
    const mf_head *h = (const mf_head *) b;
    if (!b || size < sizeof(mf_head) || memcmp(h->magic, "MUSEFFN3", 8) || h->n_layer > MF_LAYERS || h->n_embd % 256 || h->n_ff % MF_CHUNK || h->n_embd / 512 > 64) {
        fprintf(stderr, "muse_ffn: %s を読めません。ふつうの計算を使います\n", path);
        return -1;
    }
    const size_t E = h->n_embd, F = h->n_ff;
    S.E = (int) E; S.F = (int) F;
    float want = keep ? (float) atof(keep) / 100.0f : 0.1f;
    for (uint32_t i = 0; i < h->n_thr && i < 16; i++) {
        if (fabsf(h->frac[i] - want) < fabsf(h->frac[S.k] - want)) S.k = (int) i;
    }
    const float margin = keep && strchr(keep, 'g') ? (float) atof(strchr(keep, 'g') + 1) : 1.5f;
    volatile uint8_t sink = 0;
    for (uint32_t i = 0; i < h->n_layer; i++) {
        const size_t R = h->l[i].rank, K = h->n_thr, nf = 4 * E + 6 * F + 16 + R + K * (F + E + R), nb = F * E / 8;
        const size_t end = h->l[i].off + (nf * 4 + (K + 1) * R * E + 4095) / 4096 * 4096 + nb + F * E;
        if (h->l[i].il >= MF_LAYERS || end > size) return -1;
        mf_layer *l = &S.l[h->l[i].il];
        const float *f = (const float *) (b + h->l[i].off), *q, *sc = f + 2 * E;
        l->rank = (int) R; l->D = (int) E;
        l->xin = f; l->out = f + E; l->tu = sc + F; l->td = l->tu + F;
        const float thr = l->td[F + S.k];
        l->mu = l->td + F + 16; l->cr = l->mu + E; l->ts = l->cr + E;
        const float *bi = l->ts + F, *sd = bi + F;
        l->ps = sd + F;
        q = l->ps + R + S.k * (F + E + R);
        l->mean = q; l->con = q + F; l->ms = q + F + E;
        l->P = (const int8_t *) (f + nf); l->M = l->P + (S.k + 1) * R * E;
        l->bits = b + end - F * E - nb; l->rows = b + end - F * E;
        l->gt = (float *) ggml_aligned_malloc(2 * F * sizeof(float)); l->tau = l->gt + F;
        for (size_t j = 0; j < F; j++) {  // silu(g) * 重要度 >= しきい値 になる g の下限
            const float t = thr / MAX(sc[j], 1e-12f);
            float v = MAX(t, 1.0f);
            for (int z = 0; z < 60; z++) v = t * (1 + expf(-v));
            l->gt[j] = v; l->tau[j] = (v - bi[j] - margin * sd[j]) / l->ts[j];
        }
    }
    for (size_t i = 0; i < size; i += 4096) sink ^= b[i];  // 先にメモリへ読み込む
    // 設定の書き方: "4" = 4%。"4m1" = 1トークンのときだけ、"4p4" = 4スレッドで次の層を先読み、"4g1.0" = 候補の余裕、"4c" = 1bit版の列をしぼる、"4r" = 作り直した見積もり
    S.max_nt = MF_NT;
    if (keep && strchr(keep, 'm')) S.max_nt = MAX(1, MIN(MF_NT, atoi(strchr(keep, 'm') + 1)));
    if (keep && strchr(keep, 'p')) S.pre = atoi(strchr(keep, 'p') + 1);
    if (keep && strchr(keep, 'c')) mf_cols(path, margin);
    if (keep && strchr(keep, 'r')) mf_fix(path);
    S.y = (float *) ggml_aligned_malloc((size_t) MF_THREADS * MF_NT * (E + 32) * sizeof(float));
    S.xq = (int8_t *) ggml_aligned_malloc(MF_NT * E);
    S.lut = (int8_t *) ggml_aligned_malloc(MF_NT * E * 4);
    S.sk = (float *) ggml_aligned_malloc(MF_NT * (E / 512) * sizeof(float));
    S.xs = (float *) ggml_aligned_malloc(MF_NT * (E / 256) * sizeof(float));
    S.xq2 = (int8_t *) ggml_aligned_malloc(MF_NT * E);
    S.xs2 = (float *) ggml_aligned_malloc(MF_NT * (E / 256) * sizeof(float));
    S.z = (float *) ggml_aligned_malloc((size_t) MF_THREADS * MF_NT * (E + 32) * sizeof(float));
    S.qs = ggml_row_size(GGML_TYPE_Q8_K, E);
    S.q8k = (char *) ggml_aligned_malloc(MF_NT * S.qs);
    S.log = getenv("MUSE_FFN_LOG");
    fprintf(stderr, "muse_ffn: %u層で、効いている %.0f%% だけを計算します\n", h->n_layer, (double) (100 * h->frac[S.k]));
    return 1;
}

// 入力を256個ごとの倍率つき int8 にする
static float mf_quant(const float *x, const float *xin, int8_t *xq, float *xs, int b0, int b1) {
    float off = 0;
    for (int b = b0 * 256; b < b1 * 256; b += 256) {
        float mx = 1e-20f, v[256];
        int sum = 0;
        for (int i = 0; i < 256; i++) { v[i] = x[b + i] * xin[b + i]; mx = MAX(mx, fabsf(v[i])); }
        const float s = mx / 127.0f;
        for (int i = 0; i < 256; i++) { const int q = (int) lrintf(v[i] / s); xq[b + i] = (int8_t) q; sum += q; }
        xs[b / 256] = s;
        off += 8.0f * s * sum;
    }
    return off;
}

static inline float mf_hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)));
}

static inline float mf_dot(const uint8_t *r, int E, const int8_t *xq, const float *xs, float off) {
    const __m256i m = _mm256_set1_epi8(15);
    __m256 acc = _mm256_setzero_ps();
    const __m256i *x = (const __m256i *) xq;
    for (int b = 0; b < E / 256; b++, r += 128, x += 8) {
        __m256i s0 = _mm256_setzero_si256(), s1 = s0;
#pragma GCC unroll 4
        for (int j = 0; j < 4; j++) {
            const __m256i q = _mm256_loadu_si256((const __m256i *) (r + 32 * j));
            s0 = MF_DP(s0, _mm256_and_si256(q, m), _mm256_load_si256(x + 2 * j));
            s1 = MF_DP(s1, _mm256_and_si256(_mm256_srli_epi16(q, 4), m), _mm256_load_si256(x + 2 * j + 1));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(xs[b]), _mm256_cvtepi32_ps(_mm256_add_epi32(s0, s1)), acc);
    }
    return mf_hsum(acc) - off;
}

// 16部品ぶんの down 行をまとめて足し込む
static void mf_add(const uint8_t *const *r, const float *c, int n, int E, float *y, float *corr) {
    float mx = 1e-30f, sum = 0;
    for (int i = 0; i < n; i++) mx = MAX(mx, fabsf(c[i]));
    const float s = mx / 127.0f;
    __m256i cp[MF_GROUP / 2];
    static const uint8_t zero[4096 * 4] = { 0 };
    const uint8_t *p[MF_GROUP];
    for (int i = 0; i < MF_GROUP; i += 2) {
        const int a = i < n ? (int) lrintf(c[i] / s) : 0, b = i + 1 < n ? (int) lrintf(c[i + 1] / s) : 0;
        cp[i / 2] = _mm256_set1_epi16((short) ((a & 255) | (b << 8)));
        p[i] = i < n ? r[i] : zero;
        p[i + 1] = i + 1 < n ? r[i + 1] : zero;
        sum += a + b;
    }
    *corr += 8.0f * s * sum;
    const __m256i m = _mm256_set1_epi8(15);
    const __m256 vs = _mm256_set1_ps(s);
    for (int e = 0; e < E; e += 64, y += 64) {
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
#pragma GCC unroll 8
        for (int i = 0; i < MF_GROUP; i += 2) {
            const __m256i u = _mm256_loadu_si256((const __m256i *) (p[i] + e / 2)), v = _mm256_loadu_si256((const __m256i *) (p[i + 1] + e / 2));
            const __m256i ul = _mm256_and_si256(u, m), vl = _mm256_and_si256(v, m);
            const __m256i uh = _mm256_and_si256(_mm256_srli_epi16(u, 4), m), vh = _mm256_and_si256(_mm256_srli_epi16(v, 4), m);
            a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(ul, vl), cp[i / 2]));
            a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(ul, vl), cp[i / 2]));
            a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(uh, vh), cp[i / 2]));
            a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(uh, vh), cp[i / 2]));
        }
        // unpack は128bitごとなので、要素の順番は a0低 a1低 a0高 a1高
        const __m128i o[8] = { _mm256_castsi256_si128(a0), _mm256_castsi256_si128(a1), _mm256_extracti128_si256(a0, 1), _mm256_extracti128_si256(a1, 1),
                               _mm256_castsi256_si128(a2), _mm256_castsi256_si128(a3), _mm256_extracti128_si256(a2, 1), _mm256_extracti128_si256(a3, 1) };
#pragma GCC unroll 8
        for (int j = 0; j < 8; j++) {
            _mm256_store_ps(y + 8 * j, _mm256_fmadd_ps(vs, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(o[j])), _mm256_load_ps(y + 8 * j)));
        }
    }
}

// ---- 1bitの重み (符号だけ) との内積。4個組ごとに16通りの和の表を作り、32行をまとめて引く ----
#define SK_CH 64  // 一度に足す組数 (x2)
static inline float sk_base(const float *x, const float *mu, int e0, int e1) {
    __m256 a = _mm256_setzero_ps(), b = a;
    for (int e = e0; e < e1; e += 16) {
        a = _mm256_fmadd_ps(_mm256_loadu_ps(x + e), _mm256_loadu_ps(mu + e), a);
        b = _mm256_fmadd_ps(_mm256_loadu_ps(x + e + 8), _mm256_loadu_ps(mu + e + 8), b);
    }
    return mf_hsum(_mm256_add_ps(a, b));
}
// 8*SK_CH 列ごとの区切りの c0 番から c1 番の手前まで。idx があれば、その番号の列だけを使う
static void sk_table(const float *x, const int32_t *idx, const float *cr, int c0, int c1, int8_t *l, float *sc) {
    float v[8 * SK_CH];
    l += (size_t) c0 * 32 * SK_CH;
    for (int c = c0; c < c1; c++) {
        float mx = 1e-20f;
        const float *q = cr + c * 8 * SK_CH;
        if (idx) { const int32_t *z = idx + c * 8 * SK_CH; for (int e = 0; e < 8 * SK_CH; e++) v[e] = x[z[e]] * q[e]; }
        else for (int e = 0; e < 8 * SK_CH; e++) v[e] = x[c * 8 * SK_CH + e] * q[e];
        for (int g = 0; g < 2 * SK_CH; g++) mx = MAX(mx, fabsf(v[4 * g]) + fabsf(v[4 * g + 1]) + fabsf(v[4 * g + 2]) + fabsf(v[4 * g + 3]));
        const float r = 127.0f / mx;
        sc[c] = 1 / r;
        for (int g = 0; g < 2 * SK_CH; g++, l += 16) {
            const __m256 a = _mm256_set1_ps(v[4 * g] * r), b = _mm256_set1_ps(v[4 * g + 1] * r), d = _mm256_set1_ps(v[4 * g + 2] * r), e = _mm256_set1_ps(v[4 * g + 3] * r);
            const __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(a, _mm256_setr_ps(-1, 1, -1, 1, -1, 1, -1, 1)), _mm256_mul_ps(b, _mm256_setr_ps(-1, -1, 1, 1, -1, -1, 1, 1))), _mm256_mul_ps(d, _mm256_setr_ps(-1, -1, -1, -1, 1, 1, 1, 1)));
            const __m256i lo = _mm256_cvtps_epi32(_mm256_sub_ps(s, e)), hi = _mm256_cvtps_epi32(_mm256_add_ps(s, e));
            const __m256i w = _mm256_permute4x64_epi64(_mm256_packs_epi32(lo, hi), 0xd8);
            _mm_storeu_si128((__m128i *) l, _mm_packs_epi16(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1)));
        }
    }
}

// 32行 x (8*SK_CH) 列ぶんを acc に足す
static inline void sk_add(const uint8_t *W, const int8_t *l, float scale, __m256 acc[4]) {
    const __m256i m = _mm256_set1_epi8(15), one = _mm256_set1_epi8(1);
    __m256i a0 = _mm256_setzero_si256(), a1 = a0;
    for (int g = 0; g < SK_CH; g++, l += 32) {
        const __m256i v = _mm256_loadu_si256((const __m256i *) (W + 32 * g));
        const __m256i r0 = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) l)), _mm256_and_si256(v, m));
        const __m256i r1 = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (l + 16))), _mm256_and_si256(_mm256_srli_epi16(v, 4), m));
        a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(one, _mm256_unpacklo_epi8(r0, r1)));
        a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(one, _mm256_unpackhi_epi8(r0, r1)));
    }
    const __m256 s = _mm256_set1_ps(scale);
    acc[0] = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a0))), acc[0]);
    acc[1] = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a1))), acc[1]);
    acc[2] = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(a0, 1))), acc[2]);
    acc[3] = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(a1, 1))), acc[3]);
}

static int mf_layer_of(const struct ggml_tensor *w, const char *kind) {
    int il = -1, n = 0;
    if (!w || sscanf(w->name, "blk.%d.%n", &il, &n) != 1 || n == 0 || strcmp(w->name + n, kind)) return -1;
    return il;
}

// ---- GPUが計算している間に、次の層の1bit版をキャッシュへ読み込んでおく ----
static struct { const uint8_t *p; size_t n; atomic_int seq; } mf_pre;
static void mf_touch(int k, int of) {
    const size_t a = mf_pre.n / of * k, b = mf_pre.n / of * (k + 1);
    const uint8_t *p = mf_pre.p;
    const int seq = atomic_load(&mf_pre.seq);
    __m256i s = _mm256_setzero_si256();
    for (size_t i = a; i < b; i += 256) {
        s = _mm256_xor_si256(s, _mm256_load_si256((const __m256i *) (p + i)));
        s = _mm256_xor_si256(s, _mm256_load_si256((const __m256i *) (p + i + 64)));
        s = _mm256_xor_si256(s, _mm256_load_si256((const __m256i *) (p + i + 128)));
        s = _mm256_xor_si256(s, _mm256_load_si256((const __m256i *) (p + i + 192)));
        if ((i & 0xffff) == 0 && atomic_load_explicit(&mf_pre.seq, memory_order_relaxed) != seq) break;  // 本番が始まったらやめる
    }
    volatile int sink = _mm256_extract_epi32(s, 0);
    (void) sink;
}
#ifdef _WIN32
static HANDLE mf_ev[16];
static DWORD WINAPI mf_worker(LPVOID a) {
    const int k = (int) (intptr_t) a;
    for (;;) { WaitForSingleObject(mf_ev[k], INFINITE); mf_touch(k, S.pre); }
    return 0;
}
static void mf_pre_start(void) {
    S.pre = MIN(S.pre, 16);
    for (int k = 0; k < S.pre; k++) { mf_ev[k] = CreateEventA(NULL, FALSE, FALSE, NULL); CreateThread(NULL, 0, mf_worker, (LPVOID) (intptr_t) k, 0, NULL); }
}
static void mf_pre_kick(const uint8_t *p, size_t n) {
    mf_pre.p = p; mf_pre.n = n;
    atomic_fetch_add(&mf_pre.seq, 1);
    for (int k = 0; k < S.pre; k++) SetEvent(mf_ev[k]);
}
#else
static void mf_pre_start(void) { S.pre = 0; }
static void mf_pre_kick(const uint8_t *p, size_t n) { (void) p; (void) n; }
#endif

// 選ばなかった分の見積もりを足す (P で縮めて M で戻す)
static void mf_rest(const mf_layer *l, const float *x, int j, int E, float *y) {
    const int8_t *P = l->P + (size_t) j * E, *M = l->M + (size_t) j * E;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0;
    for (int e = 0; e < E; e += 16) {
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (P + e)))), _mm256_loadu_ps(x + e), a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (P + e + 8)))), _mm256_loadu_ps(x + e + 8), a1);
    }
    const __m256 v = _mm256_set1_ps(mf_hsum(_mm256_add_ps(a0, a1)) * l->ps[j] * l->ms[j]);
    for (int e = 0; e < E; e += 8) _mm256_store_ps(y + e, _mm256_fmadd_ps(v, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (M + e)))), _mm256_load_ps(y + e)));
}

// 同じことを 4bit の P と M で、16行ずつまとめてする (R は16の倍数)。g0〜g1 は16行の組の番号
static void mf_rest4(const mf_layer *l, int g0, int g1, int nt, int E, float *Y, float *Z) {
    float corr[MF_NT] = { 0 };
    if (g0 >= g1) return;
    for (int t = 0; t < nt; t++) memset(Z + (size_t) t * (E + 32), 0, E * sizeof(float));
    for (int g = g0 * MF_GROUP; g < g1 * MF_GROUP; g += MF_GROUP) {
        const uint8_t *r[MF_GROUP];
        for (int t = 0; t < nt; t++) {
            float c[MF_GROUP];
            for (int i = 0; i < MF_GROUP; i++) c[i] = mf_dot(l->P4 + (size_t) (g + i) * (E / 2), E, S.xq2 + (size_t) t * E, S.xs2 + t * (E / 256), S.off2[t]) * l->ps4[g + i] * l->ms4[g + i];
            for (int i = 0; i < MF_GROUP; i++) r[i] = l->M4 + (size_t) (g + i) * (E / 2);
            mf_add(r, c, MF_GROUP, E, Z + (size_t) t * (E + 32), &corr[t]);
        }
    }
    for (int t = 0; t < nt; t++) {
        float *y = Y + (size_t) t * (E + 32);
        const float *z = Z + (size_t) t * (E + 32);
        const __m256 q = _mm256_set1_ps(corr[t]);
        for (int e = 0; e < E; e += 8) _mm256_store_ps(y + e, _mm256_fmadd_ps(_mm256_sub_ps(_mm256_load_ps(z + e), q), _mm256_loadu_ps(l->mc + e), _mm256_load_ps(y + e)));
    }
}

// 入力の記録 (MUSE_DUMP にファイル名)。あとで CPU の計算だけを再生して、速さと答えを比べるため。1語ずつの計算だけを、層ごとに MUSE_DUMP_N 個まで
static void mf_dump(int kind, const void *x, size_t n) {
    static FILE *f; static int st, left[64];
    if (st < 0) return;
    if (!st) {
        const char *e = getenv("MUSE_DUMP"), *m = getenv("MUSE_DUMP_N");
        f = e && *e ? fopen(e, "wb") : NULL;
        st = f ? 1 : -1;
        for (int i = 0; i < 64; i++) left[i] = m ? atoi(m) : 200;
        if (!f) return;
    }
    static int only = -2;  // MUSE_DUMP_K: この層だけ (63 は単語選び)
    if (only == -2) only = getenv("MUSE_DUMP_K") ? atoi(getenv("MUSE_DUMP_K")) : -1;
    if (only >= 0 && kind != only) return;
    if (left[kind & 63]-- <= 0) return;
    fwrite(&kind, 4, 1, f); fwrite(x, 1, n, f); fflush(f);
}

// 先読みの距離: 見渡しのバイト数、正確なゲートの行数、up と down の行数。MUSE_PF=4096,2,2 の形
static int mf_pd[3] = { 4096, 2, 2 };
static void mf_pf(void) {
    const char *e = getenv("MUSE_PF");
    if (e) sscanf(e, "%d,%d,%d", &mf_pd[0], &mf_pd[1], &mf_pd[2]);
}
static inline int mf_skip(uint64_t m, int k) {  // k 個先の印の場所。なければ -1
    while (m && k-- > 0) m &= m - 1;
    return m ? __builtin_ctzll(m) : -1;
}
static int64_t mf_ph[6];  // スレッド0が、それぞれの段階で使った時間

int muse_ffn_try(const struct ggml_cgraph *g, int n, const struct ggml_compute_params *p) {
    if (mf_state < 0 || n + 3 >= g->n_nodes) return 0;
    struct ggml_tensor *a = g->nodes[n], *b = g->nodes[n + 1], *u = g->nodes[n + 2], *d = g->nodes[n + 3];
    if (a->op != GGML_OP_MUL_MAT || b->op != GGML_OP_MUL_MAT || u->op != GGML_OP_GLU || d->op != GGML_OP_MUL_MAT || a->ne[1] > MF_NT || a->ne[1] < 1 || a->ne[2] != 1 || a->ne[3] != 1 || a->src[2] || b->src[2] || d->src[2]) return 0;
    if (ggml_get_glu_op(u) != GGML_GLU_OP_SWIGLU || d->src[1] != u || a->src[1] != b->src[1] || a->src[1]->type != GGML_TYPE_F32) return 0;
    const struct ggml_tensor *gt = u->src[0], *up = u->src[1];
    if (!((gt == a && up == b) || (gt == b && up == a)) || ggml_get_op_params_i32(u, 1) != 0) return 0;
    const int il = mf_layer_of(gt->src[0], "ffn_gate.weight");
    if (il < 0 || il >= MF_LAYERS || mf_layer_of(up->src[0], "ffn_up.weight") != il || mf_layer_of(d->src[0], "ffn_down.weight") != il) return 0;
    if (mf_state == 0) {  // 最初の1回だけ。全スレッドがここに来る
        if (p->ith == 0) { const int s = mf_init(); mf_pf(); if (s > 0 && S.pre) mf_pre_start(); ggml_barrier(p->threadpool); mf_state = s; ggml_barrier(p->threadpool); }
        else { ggml_barrier(p->threadpool); ggml_barrier(p->threadpool); }
        if (mf_state < 0) return 0;
    }
    const struct ggml_tensor *w = gt->src[0], *x = a->src[1];
    mf_layer *l = &S.l[il];
    const int E = S.E, F = S.F, ith = p->ith, nth = p->nth, nt = (int) a->ne[1], D = l->D, C = D / (8 * SK_CH);
    if (!l->rows || w->ne[0] != E || w->ne[1] != F || w->type != GGML_TYPE_Q2_K || nth > MF_THREADS || nt > S.max_nt) return 0;
#define MF_X(t) ((const float *) ((const char *) x->data + (size_t) (t) * x->nb[1]))

    if (ith == 0) {
        if (nt == 1) mf_dump(il, x->data, (size_t) E * 4);
        if (!l->gate) l->gate = mf_copy(w);
        if (S.pre) atomic_fetch_add(&mf_pre.seq, 1);  // 先読みを止める
        if (S.log) { S.t0 = ggml_time_us(); if (S.last && nt == 1 && il > 0) { S.gap += S.t0 - S.last; S.ngap++; } }
        atomic_store_explicit(&S.chunk, 0, memory_order_relaxed);
    }
    float *Y = S.y + (size_t) ith * MF_NT * (E + 32);
    for (int t = 0; t < nt; t++) memset(Y + (size_t) t * (E + 32), 0, E * sizeof(float));
    if (nt == 1) {
        // 準備も全スレッドで分ける (256個ごとの区切り)
        const int nb = E / 256, b0 = nb * ith / nth, b1 = nb * (ith + 1) / nth;
        const float *f = MF_X(0);
        S.part[ith][0] = mf_quant(f, l->xin, S.xq, S.xs, b0, b1);
        if (l->r4) S.part[ith][2] = mf_quant(f, l->pin, S.xq2, S.xs2, b0, b1);
        S.part[ith][1] = sk_base(f, l->mu, b0 * 256, b1 * 256);
        if (b1 > b0) quantize_row_q8_K(f + b0 * 256, S.q8k + b0 * (S.qs / nb), (b1 - b0) * 256);
        sk_table(f, l->idx, l->cr, C * ith / nth, C * (ith + 1) / nth, S.lut, S.sk);
        ggml_barrier(p->threadpool);
        if (ith == 0) {
            float o = 0, m = 0, o2 = 0;
            for (int k = 0; k < nth; k++) { o += S.part[k][0]; m += S.part[k][1]; o2 += S.part[k][2]; }
            S.off[0] = o; S.base[0] = m; S.off2[0] = o2;
        }
        ggml_barrier(p->threadpool);
    } else {
        ggml_barrier(p->threadpool);
        for (int t; (t = atomic_fetch_add_explicit(&S.chunk, 1, memory_order_relaxed)) < nt; ) {
            S.off[t] = mf_quant(MF_X(t), l->xin, S.xq + (size_t) t * E, S.xs + t * (E / 256), 0, E / 256);
            if (l->r4) S.off2[t] = mf_quant(MF_X(t), l->pin, S.xq2 + (size_t) t * E, S.xs2 + t * (E / 256), 0, E / 256);
            quantize_row_q8_K(MF_X(t), S.q8k + t * S.qs, E);
            S.base[t] = sk_base(MF_X(t), l->mu, 0, E);
            sk_table(MF_X(t), l->idx, l->cr, 0, C, S.lut + (size_t) t * D * 4, S.sk + t * C);
        }
        ggml_barrier(p->threadpool);
        if (ith == 0) atomic_store_explicit(&S.chunk, 0, memory_order_relaxed);
        ggml_barrier(p->threadpool);
    }

    const int tm = S.log && ith == 0 && nt == 1;
    int64_t z0 = 0, z1 = 0, z2 = 0, z3 = 0, zg = 0, zu = 0, zs = 0;
    if (tm) z0 = ggml_time_us();
    if (l->r4) mf_rest4(l, l->r4 / MF_GROUP * ith / nth, l->r4 / MF_GROUP * (ith + 1) / nth, nt, E, Y, S.z + (size_t) ith * MF_NT * (E + 32));
    for (int j = l->rank * ith / nth; j < l->rank * (ith + 1) / nth; j++) for (int t = 0; t < nt; t++) mf_rest(l, MF_X(t), j, E, Y + (size_t) t * (E + 32));

    if (tm) z1 = ggml_time_us();
    const uint8_t *row[MF_NT][MF_GROUP];
    float co[MF_NT][MF_GROUP], corr[MF_NT] = { 0 };
    int ng[MF_NT] = { 0 };
    int64_t used = 0, ncand = 0;
    const size_t gb = w->nb[1], bs = (size_t) D * 4;
    const int pd0 = mf_pd[0], pd1 = mf_pd[1], pd2 = mf_pd[2];
    for (int c; (c = atomic_fetch_add_explicit(&S.chunk, 1, memory_order_relaxed)) * MF_CHUNK < F; ) {
        const int i0 = c * MF_CHUNK;
        uint64_t hit[MF_NT] = { 0 }, any = 0;
        const int64_t y0 = tm ? ggml_time_us() : 0;
        for (int h = 0; h < MF_CHUNK / 32; h++) {
            const uint8_t *W = l->bits + (size_t) (i0 / 32 + h) * bs;
            __m256 acc[MF_NT][4];
            for (int t = 0; t < nt; t++) for (int j = 0; j < 4; j++) acc[t][j] = _mm256_setzero_ps();
            for (int z = 0; z < C; z++, W += 32 * SK_CH) {
                if (pd0) for (int q = 0; q < 32 * SK_CH; q += 64) _mm_prefetch((const char *) W + pd0 + q, _MM_HINT_T0);
                for (int t = 0; t < nt; t++) sk_add(W, S.lut + (size_t) t * D * 4 + (size_t) z * 32 * SK_CH, S.sk[t * C + z], acc[t]);
            }
            const float *tau = l->tau + i0 + 32 * h, *ts = l->ts + i0 + 32 * h;
            for (int j = 0; j < 4; j++) {  // base + ts*acc >= tau0 を、ts で割った形で比べる
                const __m256 rc = _mm256_rcp_ps(_mm256_loadu_ps(ts + 8 * j)), ta = _mm256_loadu_ps(tau + 8 * j);
                for (int t = 0; t < nt; t++) {
                    const __m256 lim = _mm256_fnmadd_ps(rc, _mm256_set1_ps(S.base[t]), ta);
                    hit[t] |= (uint64_t) (unsigned) _mm256_movemask_ps(_mm256_cmp_ps(acc[t][j], lim, _CMP_GE_OQ)) << (32 * h + 8 * j);
                }
            }
        }
        for (int t = 0; t < nt; t++) { any |= hit[t]; ncand += __builtin_popcountll(hit[t]); }

        const int64_t y1 = tm ? ggml_time_us() : 0;
        // 正確なゲート
        float gv[MF_CHUNK][MF_NT];
        uint64_t sel[MF_NT] = { 0 }, some = 0;
        for (uint64_t m = any; m; m &= m - 1) {
            const int i = __builtin_ctzll(m);
            const int q = pd1 ? mf_skip(m, pd1) : -1;
            if (q >= 0) {
                const char *f = l->gate + (size_t) (i0 + q) * gb;
                for (size_t z = 0; z < gb; z += 64) _mm_prefetch(f + z, _MM_HINT_T0);
            }
            for (int t = 0; t < nt; t++) {
                if (!(hit[t] >> i & 1)) continue;
                float v;
                ggml_vec_dot_q2_K_q8_K(E, &v, 0, l->gate + (size_t) (i0 + i) * gb, 0, S.q8k + t * S.qs, 0, 1);
                if (v >= l->gt[i0 + i]) { gv[i][t] = v / (1 + expf(-v)); sel[t] |= 1ull << i; some |= 1ull << i; }
            }
        }
        const int64_t y2 = tm ? ggml_time_us() : 0;
        // 残ったものだけ up と down
        for (uint64_t m = some; m; m &= m - 1) {
            const int k = __builtin_ctzll(m), i = i0 + k;
            const int q = pd2 ? mf_skip(m, pd2) : -1;
            if (q >= 0) {
                const char *f = (const char *) l->rows + (size_t) (i0 + q) * E;
                for (int z = 0; z < E; z += 64) _mm_prefetch(f + z, _MM_HINT_T0);
            }
            const uint8_t *rw = l->rows + (size_t) i * E;
            for (int t = 0; t < nt; t++) {
                if (!(sel[t] >> k & 1)) continue;
                const float v = gv[k][t] * l->tu[i] * mf_dot(rw, E, S.xq + (size_t) t * E, S.xs + t * (E / 256), S.off[t]);
                row[t][ng[t]] = rw + E / 2;
                co[t][ng[t]++] = (v - l->mean[i]) * l->td[i];
                if (ng[t] == MF_GROUP) { mf_add(row[t], co[t], ng[t], E, Y + (size_t) t * (E + 32), &corr[t]); ng[t] = 0; }
                used++;
            }
        }
        if (tm) { const int64_t y3 = ggml_time_us(); zs += y1 - y0; zg += y2 - y1; zu += y3 - y2; }
    }
    for (int t = 0; t < nt; t++) {
        if (ng[t]) mf_add(row[t], co[t], ng[t], E, Y + (size_t) t * (E + 32), &corr[t]);
        S.corr[ith][t] = corr[t];
    }
    S.used[ith][0] += used;
    S.used[ith][1] += ncand;
    if (tm) z2 = ggml_time_us();
    ggml_barrier(p->threadpool);
    if (tm) { z3 = ggml_time_us(); mf_ph[0] += z0 - S.t0; mf_ph[1] += z1 - z0; mf_ph[2] += zs; mf_ph[3] += zg; mf_ph[4] += zu; mf_ph[5] += z3 - z2; }

    const int step = (E / 16 + nth - 1) / nth * 16, e0 = MIN(E, ith * step), e1 = MIN(E, e0 + step);
    for (int t = 0; t < nt; t++) {
        float cs = 0, *o = (float *) ((char *) d->data + (size_t) t * d->nb[1]);
        for (int k = 0; k < nth; k++) cs += S.corr[k][t];
        for (int e = e0; e < e1; e += 16) {
            __m256 v0 = _mm256_setzero_ps(), v1 = v0;
            for (int k = 0; k < nth; k++) {
                const float *y = S.y + ((size_t) k * MF_NT + t) * (E + 32) + e;
                v0 = _mm256_add_ps(v0, _mm256_load_ps(y));
                v1 = _mm256_add_ps(v1, _mm256_load_ps(y + 8));
            }
            const __m256 q = _mm256_set1_ps(cs);
            _mm256_storeu_ps(o + e, _mm256_mul_ps(_mm256_add_ps(_mm256_sub_ps(v0, q), _mm256_loadu_ps(l->con + e)), _mm256_loadu_ps(l->out + e)));
            _mm256_storeu_ps(o + e + 8, _mm256_mul_ps(_mm256_add_ps(_mm256_sub_ps(v1, q), _mm256_loadu_ps(l->con + e + 8)), _mm256_loadu_ps(l->out + e + 8)));
        }
    }
    if (ith == 0) {
        if (S.pre && nt == 1) {  // 次に来る層 (最後なら最初の層) を先読みさせる
            const mf_layer *z = il + 1 < MF_LAYERS && S.l[il + 1].rows ? &S.l[il + 1] : NULL;
            for (int k = 0; !z && k <= il; k++) if (S.l[k].rows) z = &S.l[k];
            if (z != l) mf_pre_kick(z->bits, (size_t) F * z->D / 8);
        }
        if (S.log) {
            const int m = nt > 1;
            S.last = ggml_time_us();
            S.us[m] += S.last - S.t0; S.calls[m]++; S.tokens[m] += nt;
            if ((S.calls[0] + S.calls[1]) % 1100 == 0) {
                int64_t c1 = 0, c2 = 0;
                for (int i = 0; i < MF_THREADS; i++) { c1 += S.used[i][0]; c2 += S.used[i][1]; }
                FILE *f = fopen(S.log, "w");
                const double tk = (double) (S.tokens[0] + S.tokens[1]) * F;
                if (f) {
                    fprintf(f, "cand=%.4f used=%.4f gap=%.3f", c2 / tk, c1 / tk, S.gap / 1000.0 / MAX(1, S.ngap));
                    const double c_ = 1000.0 * MAX(1, S.calls[0]);
                    fprintf(f, " | 準備 %.3f 見積もり %.3f 見渡し %.3f ゲート %.3f up/down %.3f そろうのを待つ %.3f", mf_ph[0] / c_, mf_ph[1] / c_, mf_ph[2] / c_, mf_ph[3] / c_, mf_ph[4] / c_, mf_ph[5] / c_);
                    for (int k = 0; k < 2; k++) if (S.calls[k]) fprintf(f, " | %s n=%lld tokens=%.1f ms_per_layer=%.3f", k ? "multi" : "single", (long long) S.calls[k], (double) S.tokens[k] / S.calls[k], S.us[k] / 1000.0 / S.calls[k]);
                    fclose(f);
                }
            }
        }
    }
    return 3;
}

// ---- 単語を選ぶ計算。全単語を1bitの重みでおおまかに計算し、上位だけ正確に計算し直す ----
// ファイルの形: 見出し(4096) → float 平均の行 E, 入力倍率 D, 行の倍率 V, int32 使う列の番号 D → 4096境界 1bitの重み V x D (32行ずつ、4個組の符号を4bitにし、2組を1バイトに)
// 列は、重みの大きい順に D 個だけ使う (D = E なら全部)
typedef struct { char magic[8]; uint32_t V, E, D, pad; float range, shift; } mo_head;
#define MO_NT 64
#define MO_CH SK_CH
#define MO_MAXD 8192
static struct {
    int V, E, D, D0;  // D0: ファイルの列の数、D: 使う列の数 (効きの大きい順なので、前から使う)
    const float *mu, *cr, *rs; const int32_t *idx; const uint8_t *B;
    float range, base[MO_NT], *sc, mx[MF_THREADS][MO_NT];
    int8_t *lut; char *q; const char *W; size_t qs;
    atomic_int chunk;
    int64_t t0, us, n, tok, cnt[MF_THREADS][8], ph[2][4], pn[2];
    const char *log;
} O;
static int mo_state;
// 見渡しを GPU がすませていれば、その答え (全部の単語の、おおまかな値) を使う (src/gpu/out.cu)。chk: GPU が使った入力のはじめの16個。同じ入力のものか、ここで確かめる
static const float *go_lg, *go_chk; static int go_n, go_on; static int64_t go_hit, go_miss;
void muse_set_gout(const float *lg, const float *chk, int n) { go_lg = lg; go_chk = chk; go_n = n; }

static int mo_init(void) {
    const char *path = getenv("MUSE_OUT"), *rg = getenv("MUSE_OUT_RANGE");
    size_t size = 0;
    if (!path || !*path) return -1;
    const uint8_t *b = mf_map(path, &size);
    const mo_head *h = (const mo_head *) b;
    if (!b || size < 4096 || memcmp(h->magic, "MUSEOUT3", 8) || h->D > h->E || h->D > MO_MAXD || h->D % (8 * MO_CH) || h->V % 32) { fprintf(stderr, "muse_out: %s を読めません。ふつうの計算を使います\n", path); return -1; }
    const size_t V = h->V, E = h->E, D = h->D, at = 4096 + ((E + 2 * D + V) * 4 + 4095) / 4096 * 4096;
    if (at + V * D / 8 > size) return -1;
    O.V = (int) V; O.E = (int) E; O.D = (int) D; O.range = rg ? (float) atof(rg) : h->range;
    O.mu = (const float *) (b + 4096); O.cr = O.mu + E; O.rs = O.cr + D; O.idx = (const int32_t *) (O.rs + V); O.B = b + at;
    O.D0 = O.D;
    if (getenv("MUSE_OUT_D")) { const int z = atoi(getenv("MUSE_OUT_D")) / (8 * MO_CH) * (8 * MO_CH); if (z > 0 && z < O.D) O.D = z; }
    volatile uint8_t sink = 0;
    for (size_t i = 0; i < size; i += 4096) sink ^= b[i];
    O.lut = (int8_t *) ggml_aligned_malloc(MO_NT * D * 4); O.sc = (float *) ggml_aligned_malloc(MO_NT * (D / (8 * MO_CH)) * 4);
    O.log = getenv("MUSE_OUT_LOG");
    fprintf(stderr, "muse_out: 単語の候補を1bitの重みで絞り込みます\n");
    return 1;
}

int muse_out_try(const struct ggml_tensor *d, const struct ggml_compute_params *p) {
    const struct ggml_tensor *w = d->src[0], *x = d->src[1];
    if (mo_state < 0 || strcmp(w->name, "output.weight") || d->src[2] || x->type != GGML_TYPE_F32 || d->ne[1] > MO_NT || d->ne[1] < 1 || d->ne[2] != 1 || d->ne[3] != 1 || p->nth > MF_THREADS) return 0;
    if (mo_state == 0) {
        if (p->ith == 0) { const int s = mo_init(); ggml_barrier(p->threadpool); mo_state = s; ggml_barrier(p->threadpool); }
        else { ggml_barrier(p->threadpool); ggml_barrier(p->threadpool); }
        if (mo_state < 0) return 0;
    }
    if (w->ne[0] != O.E || w->ne[1] != O.V || !ggml_is_quantized(w->type)) return 0;
    const ggml_vec_dot_t dot = ggml_get_type_traits_cpu(w->type)->vec_dot;
    const enum ggml_type vt = ggml_get_type_traits_cpu(w->type)->vec_dot_type;
    const int E = O.E, D = O.D, V = O.V, C = D / (8 * MO_CH), nt = (int) d->ne[1], ith = p->ith, nth = p->nth;
    const size_t qs = ggml_row_size(vt, E);
    if (ith == 0) {
        if (nt == 1) mf_dump(63, x->data, (size_t) E * 4);
        if (!O.W) O.W = mf_copy(w);
        O.t0 = O.log ? ggml_time_us() : 0;
        go_on = go_lg && nt <= go_n; for (int t = 0; go_on && t < nt; t++) go_on = !memcmp((const char *) x->data + t * x->nb[1], go_chk + 16 * t, 64);
        if (go_on) go_hit++; else go_miss++;
        if (qs * MO_NT > O.qs) { if (O.q) ggml_aligned_free(O.q, O.qs); O.q = (char *) ggml_aligned_malloc(qs * MO_NT); O.qs = qs * MO_NT; }
        atomic_store_explicit(&O.chunk, 0, memory_order_relaxed);
    }
    ggml_barrier(p->threadpool);
    for (int t; (t = atomic_fetch_add_explicit(&O.chunk, 1, memory_order_relaxed)) < nt; ) {
        const float *f = (const float *) ((const char *) x->data + t * x->nb[1]);
        ggml_get_type_traits_cpu(vt)->from_float(f, O.q + t * qs, E);
        if (go_on) continue;
        O.base[t] = sk_base(f, O.mu, 0, E);
        sk_table(f, O.idx, O.cr, 0, C, O.lut + (size_t) t * D * 4, O.sc + t * C);
    }
    ggml_barrier(p->threadpool);
    if (ith == 0) atomic_store_explicit(&O.chunk, 0, memory_order_relaxed);
    ggml_barrier(p->threadpool);

    float mx[MO_NT];
    const int big = nt > 1;
    int64_t t1 = 0;
    if (O.log && ith == 0) { t1 = ggml_time_us(); O.ph[big][0] += t1 - O.t0; O.pn[big]++; }
    for (int t = 0; t < nt; t++) mx[t] = -INFINITY;
    const size_t bs = (size_t) O.D0 * 4;  // 32行ぶんのバイト数
    for (int c0; (c0 = atomic_fetch_add_explicit(&O.chunk, 4, memory_order_relaxed)) * 32 < V; ) {
        if (go_on) {
            const int r0 = c0 * 32, r1 = MIN(V, r0 + 128);
            for (int t = 0; t < nt; t++) { const float *g = go_lg + (size_t) t * V; float *o = (float *) ((char *) d->data + t * d->nb[1]); __m256 q = _mm256_set1_ps(-INFINITY); for (int r = r0; r < r1; r += 8) { const __m256 v = _mm256_loadu_ps(g + r); _mm256_storeu_ps(o + r, v); q = _mm256_max_ps(q, v); } float u[8]; _mm256_storeu_ps(u, q); for (int j = 0; j < 8; j++) mx[t] = MAX(mx[t], u[j]); }
            continue;
        }
        for (int b = c0; b < MIN(V / 32, c0 + 4); b++) {
            __m256 acc[MO_NT][4];
            for (int t = 0; t < nt; t++) for (int j = 0; j < 4; j++) acc[t][j] = _mm256_setzero_ps();
            const uint8_t *W = O.B + b * bs;
            for (int c = 0; c < C; c++, W += 32 * MO_CH) {
                for (int z = 0; z < 32 * MO_CH; z += 64) _mm_prefetch((const char *) W + 4096 + z, _MM_HINT_T0);
                for (int t = 0; t < nt; t++) {
                    sk_add(W, O.lut + (size_t) t * D * 4 + (size_t) c * 32 * MO_CH, O.sc[t * C + c], acc[t]);
                }
            }
            for (int t = 0; t < nt; t++) {
                float *o = (float *) ((char *) d->data + t * d->nb[1]) + b * 32;
                __m256 q = _mm256_set1_ps(-INFINITY);
                for (int j = 0; j < 4; j++) {
                    const __m256 v = _mm256_fmadd_ps(acc[t][j], _mm256_loadu_ps(O.rs + b * 32 + 8 * j), _mm256_set1_ps(O.base[t]));
                    _mm256_storeu_ps(o + 8 * j, v);
                    q = _mm256_max_ps(q, v);
                }
                float u[8];
                _mm256_storeu_ps(u, q);
                for (int j = 0; j < 8; j++) mx[t] = MAX(mx[t], u[j]);
            }
        }
    }
    if (O.log && ith == 0) { const int64_t t2 = ggml_time_us(); O.ph[big][1] += t2 - t1; t1 = t2; }
    memcpy(O.mx[ith], mx, nt * sizeof(float));
    ggml_barrier(p->threadpool);
    if (O.log && ith == 0) { const int64_t t2 = ggml_time_us(); O.ph[big][2] += t2 - t1; t1 = t2; }
    if (ith == 0) atomic_store_explicit(&O.chunk, 0, memory_order_relaxed);
    ggml_barrier(p->threadpool);
    float th[MO_NT];
    const float k = 0.1961161345243454f, cap = 20.0f;  // このあと掛かる倍率と上限。差は最終的な単位で見る
    for (int t = 0; t < nt; t++) {
        float a = -INFINITY;
        for (int z = 0; z < nth; z++) a = MAX(a, O.mx[z][t]);
        const float f = (cap * tanhf(a * k / cap) - O.range) / cap;
        th[t] = f <= -0.999f ? -INFINITY : atanhf(f) * cap / k;
    }
    int64_t cnt = 0;
    const int step = 512;
    for (int c; (c = atomic_fetch_add_explicit(&O.chunk, 1, memory_order_relaxed)) * step < V; ) {
        for (int t = 0; t < nt; t++) {
            float *o = (float *) ((char *) d->data + t * d->nb[1]);
            for (int i = c * step; i < MIN(V, (c + 1) * step); i++) {
                if (o[i] < th[t]) continue;  // 範囲の外は、おおまかな値のまま (出ないことにすると、ずれはかえって大きかった)
                dot(E, o + i, 0, O.W + (size_t) i * w->nb[1], 0, O.q + t * qs, 0, 1);
                cnt++;
            }
        }
    }
    O.cnt[ith][0] += cnt;
    if (O.log) {
        ggml_barrier(p->threadpool);
        if (ith == 0) {
            const int64_t t2 = ggml_time_us();
            O.ph[big][3] += t2 - t1;
            O.us += t2 - O.t0; O.tok += nt;
            if (++O.n % 50 == 0) {
                int64_t c = 0;
                for (int z = 0; z < MF_THREADS; z++) c += O.cnt[z][0];
                FILE *f = fopen(O.log, "w");
                if (f) {
                    fprintf(f, "gpu=%lld/%lld calls=%lld exact_per_token=%.1f ms_per_call=%.3f", (long long) go_hit, (long long) (go_hit + go_miss), (long long) O.n, (double) c / O.tok, O.us / 1000.0 / O.n);
                    for (int g = 0; g < 2; g++) if (O.pn[g]) fprintf(f, " | %s n=%lld table=%.2f scan=%.2f wait=%.2f exact=%.2f", g ? "multi" : "single", (long long) O.pn[g], O.ph[g][0] / 1000.0 / O.pn[g], O.ph[g][1] / 1000.0 / O.pn[g], O.ph[g][2] / 1000.0 / O.pn[g], O.ph[g][3] / 1000.0 / O.pn[g]);
                    fclose(f);
                }
            }
        }
    }
    return 1;
}
// ---- 1つの層の FFN を GPU と CPU に分けて、同時に計算する (MUSE_HYB にファイル名)。
// GPU が受け持つ部品はふつうに計算し、ここでは残りの部品を「効いている分だけ計算＋残りは見積もり」で計算する。呼ぶのは src/gpu/proxy.c (GPU に計算を頼んだあと)
// ファイルの形: 見出し 4096バイト (magic, 層数, E, 0, 0, 層ごとに 番号・GPU の部品の数・CPU の部品の数 F・見渡しの列 D・8bit の行 K・4bit の行 R・場所) → 層ごとに
//   float: xin E, out E, con E, pin E, mc E, mu E, cr D, tu F, td F, gt F, tau F, ts F, mean F, 8bit の Mの倍率 K, Pの倍率 K, 4bit の Mの倍率 R, Pの倍率 R、int32: 使う列の番号 D
//   64の倍数から: int8 M (K x E), P (K x E), 4bit M (R x E/2), P (R x E/2)。4096の倍数から: 1bit版 (F x D bit)、正確なゲート (F行、q2_K)、(up行, down行) x F
typedef struct { uint32_t il, Fg, F, D, K, R; uint64_t off; } hy_ent;
typedef struct { const float *xin, *out, *con, *pin, *mc, *mu, *cr, *tu, *td, *gt, *tau, *ts, *mean, *ms, *ps, *ms4, *ps4; const int32_t *idx; const int8_t *M, *P; const uint8_t *M4, *P4, *bits, *gate, *rows; int Fg, F, D, K, R; } hy_layer;
static struct {
    int E, n; hy_layer l[MF_LAYERS];
    float *y, *z, *sk, *xs, *xs2, off[MF_NT], off2[MF_NT], base[MF_NT], corr[MF_THREADS][MF_NT], part[MF_THREADS][3]; int8_t *xq, *xq2, *lut; char *q8k; size_t qs, gs;
    atomic_int chunk; int64_t us, n1, kept, cand;
} H;

// 読み込む。返り値: 層の数 (だめなら 0)
int muse_hyb_init(const char *path) {
    if (H.n) return H.n;
    size_t size = 0; const uint8_t *b = mf_map(path, &size); const uint32_t *h = (const uint32_t *) b;
    if (!b || size < 4096 || memcmp(b, "MUSEHYB1", 8) || h[2] > MF_LAYERS || h[3] % 512) { fprintf(stderr, "muse_hyb: %s を読めません\n", path); return 0; }
    const size_t E = h[3]; const hy_ent *e = (const hy_ent *) (b + 24); H.E = (int) E; H.gs = ggml_row_size(GGML_TYPE_Q2_K, E); int mD = 0;
    for (uint32_t i = 0; i < h[2]; i++) {
        const size_t F = e[i].F, D = e[i].D, K = e[i].K, R = e[i].R; hy_layer *l = &H.l[e[i].il]; const float *f = (const float *) (b + e[i].off);
        if (e[i].il >= MF_LAYERS || F % MF_CHUNK || D % (8 * SK_CH) || D > E || R % MF_GROUP) return 0;
        l->Fg = (int) e[i].Fg; l->F = (int) F; l->D = (int) D; l->K = (int) K; l->R = (int) R; mD = MAX(mD, (int) D);
#define HY(x, n) l->x = f; f += n
        HY(xin, E); HY(out, E); HY(con, E); HY(pin, E); HY(mc, E); HY(mu, E); HY(cr, D); HY(tu, F); HY(td, F); HY(gt, F); HY(tau, F); HY(ts, F); HY(mean, F); HY(ms, K); HY(ps, K); HY(ms4, R); HY(ps4, R);
#undef HY
        l->idx = (const int32_t *) f; f += D;
        size_t at = ((size_t) ((const uint8_t *) f - b) + 63) / 64 * 64;
        l->M = (const int8_t *) (b + at); at += K * E; l->P = (const int8_t *) (b + at); at += K * E; l->M4 = b + at; at += R * E / 2; l->P4 = b + at; at += R * E / 2;
        at = (at + 4095) / 4096 * 4096; l->bits = b + at; at += F * D / 8; l->gate = b + at; at += F * H.gs; l->rows = b + at; at += F * E;
        if (at > size) { fprintf(stderr, "muse_hyb: %s が途中で切れています\n", path); return 0; }
    }
    H.y = (float *) ggml_aligned_malloc((size_t) MF_THREADS * MF_NT * (E + 32) * 4); H.z = (float *) ggml_aligned_malloc((size_t) MF_THREADS * MF_NT * (E + 32) * 4);
    H.xq = (int8_t *) ggml_aligned_malloc(MF_NT * E); H.xq2 = (int8_t *) ggml_aligned_malloc(MF_NT * E); H.lut = (int8_t *) ggml_aligned_malloc((size_t) MF_NT * mD * 4 + 64);
    H.sk = (float *) ggml_aligned_malloc(MF_NT * (E / 512) * 4 + 64); H.xs = (float *) ggml_aligned_malloc(MF_NT * (E / 256) * 4 + 64); H.xs2 = (float *) ggml_aligned_malloc(MF_NT * (E / 256) * 4 + 64);
    H.qs = ggml_row_size(GGML_TYPE_Q8_K, E); H.q8k = (char *) ggml_aligned_malloc(MF_NT * H.qs);
    volatile uint8_t sink = 0; for (size_t i = 0; i < size; i += 4096) sink ^= b[i];
    mf_pf(); H.n = (int) h[2]; fprintf(stderr, "muse_hyb: %d層の FFN を、GPU と CPU で分けて同時に計算します\n", H.n); return H.n;
}
int muse_hyb_split(int il) { return il >= 0 && il < MF_LAYERS && H.l[il].rows ? H.l[il].Fg : -1; }  // GPU が受け持つ部品の数

static void hy_work(const hy_layer *l, const float *x, int nt, float *out, int ith, int nth) {
    const int E = H.E, F = l->F, D = l->D, C = D / (8 * SK_CH), nb = E / 256;
    float *Y = H.y + (size_t) ith * MF_NT * (E + 32), *Z = H.z + (size_t) ith * MF_NT * (E + 32);
#define HX(t) (x + (size_t) (t) * E)
    for (int t = 0; t < nt; t++) memset(Y + (size_t) t * (E + 32), 0, E * 4);
    if (nt == 1) {
        const int b0 = nb * ith / nth, b1 = nb * (ith + 1) / nth;
        H.part[ith][0] = mf_quant(x, l->xin, H.xq, H.xs, b0, b1); H.part[ith][2] = l->R ? mf_quant(x, l->pin, H.xq2, H.xs2, b0, b1) : 0; H.part[ith][1] = sk_base(x, l->mu, b0 * 256, b1 * 256);
        if (b1 > b0) quantize_row_q8_K(x + b0 * 256, H.q8k + b0 * (H.qs / nb), (b1 - b0) * 256);
        sk_table(x, l->idx, l->cr, C * ith / nth, C * (ith + 1) / nth, H.lut, H.sk);
        #pragma omp barrier
        if (ith == 0) { float o = 0, m = 0, o2 = 0; for (int k = 0; k < nth; k++) { o += H.part[k][0]; m += H.part[k][1]; o2 += H.part[k][2]; } H.off[0] = o; H.base[0] = m; H.off2[0] = o2; }
        #pragma omp barrier
    } else {
        for (int t; (t = atomic_fetch_add_explicit(&H.chunk, 1, memory_order_relaxed)) < nt; ) {
            H.off[t] = mf_quant(HX(t), l->xin, H.xq + (size_t) t * E, H.xs + t * nb, 0, nb); if (l->R) H.off2[t] = mf_quant(HX(t), l->pin, H.xq2 + (size_t) t * E, H.xs2 + t * nb, 0, nb);
            quantize_row_q8_K(HX(t), H.q8k + t * H.qs, E); H.base[t] = sk_base(HX(t), l->mu, 0, E); sk_table(HX(t), l->idx, l->cr, 0, C, H.lut + (size_t) t * D * 4, H.sk + t * C);
        }
        #pragma omp barrier
        if (ith == 0) atomic_store_explicit(&H.chunk, 0, memory_order_relaxed);
        #pragma omp barrier
    }
    // 計算しない部品の見積もり
    { const int g0 = l->R / MF_GROUP * ith / nth, g1 = l->R / MF_GROUP * (ith + 1) / nth;
        if (g0 < g1) {
            float corr[MF_NT] = { 0 }; for (int t = 0; t < nt; t++) memset(Z + (size_t) t * (E + 32), 0, E * 4);
            for (int g = g0 * MF_GROUP; g < g1 * MF_GROUP; g += MF_GROUP) for (int t = 0; t < nt; t++) {
                float c[MF_GROUP]; const uint8_t *r[MF_GROUP];
                for (int i = 0; i < MF_GROUP; i++) { c[i] = mf_dot(l->P4 + (size_t) (g + i) * (E / 2), E, H.xq2 + (size_t) t * E, H.xs2 + t * nb, H.off2[t]) * l->ps4[g + i] * l->ms4[g + i]; r[i] = l->M4 + (size_t) (g + i) * (E / 2); }
                mf_add(r, c, MF_GROUP, E, Z + (size_t) t * (E + 32), &corr[t]);
            }
            for (int t = 0; t < nt; t++) { float *y = Y + (size_t) t * (E + 32); const float *z = Z + (size_t) t * (E + 32); const __m256 q = _mm256_set1_ps(corr[t]);
                for (int e = 0; e < E; e += 8) _mm256_store_ps(y + e, _mm256_fmadd_ps(_mm256_sub_ps(_mm256_load_ps(z + e), q), _mm256_loadu_ps(l->mc + e), _mm256_load_ps(y + e))); }
        } }
    { mf_layer q = { 0 }; q.P = l->P; q.M = l->M; q.ps = l->ps; q.ms = l->ms; for (int j = l->K * ith / nth; j < l->K * (ith + 1) / nth; j++) for (int t = 0; t < nt; t++) mf_rest(&q, HX(t), j, E, Y + (size_t) t * (E + 32)); }
    // 見渡し → 正確なゲート → up と down
    const uint8_t *row[MF_NT][MF_GROUP]; float co[MF_NT][MF_GROUP], corr[MF_NT] = { 0 }; int ng[MF_NT] = { 0 }; int64_t used = 0, ncand = 0; const size_t gb = H.gs, bs = (size_t) D * 4; const int pd0 = mf_pd[0], pd1 = mf_pd[1], pd2 = mf_pd[2];
    for (int c; (c = atomic_fetch_add_explicit(&H.chunk, 1, memory_order_relaxed)) * MF_CHUNK < F; ) {
        const int i0 = c * MF_CHUNK; uint64_t hit[MF_NT] = { 0 }, any = 0;
        for (int h = 0; h < MF_CHUNK / 32; h++) {
            const uint8_t *W = l->bits + (size_t) (i0 / 32 + h) * bs; __m256 acc[MF_NT][4];
            for (int t = 0; t < nt; t++) for (int j = 0; j < 4; j++) acc[t][j] = _mm256_setzero_ps();
            for (int z = 0; z < C; z++, W += 32 * SK_CH) {
                if (pd0) for (int q = 0; q < 32 * SK_CH; q += 64) _mm_prefetch((const char *) W + pd0 + q, _MM_HINT_T0);
                for (int t = 0; t < nt; t++) sk_add(W, H.lut + (size_t) t * D * 4 + (size_t) z * 32 * SK_CH, H.sk[t * C + z], acc[t]);
            }
            const float *tau = l->tau + i0 + 32 * h, *ts = l->ts + i0 + 32 * h;
            for (int j = 0; j < 4; j++) { const __m256 rc = _mm256_rcp_ps(_mm256_loadu_ps(ts + 8 * j)), ta = _mm256_loadu_ps(tau + 8 * j);
                for (int t = 0; t < nt; t++) hit[t] |= (uint64_t) (unsigned) _mm256_movemask_ps(_mm256_cmp_ps(acc[t][j], _mm256_fnmadd_ps(rc, _mm256_set1_ps(H.base[t]), ta), _CMP_GE_OQ)) << (32 * h + 8 * j); }
        }
        for (int t = 0; t < nt; t++) { any |= hit[t]; ncand += __builtin_popcountll(hit[t]); }
        float gv[MF_CHUNK][MF_NT]; uint64_t sel[MF_NT] = { 0 }, some = 0;
        for (uint64_t m = any; m; m &= m - 1) {
            const int i = __builtin_ctzll(m), q = pd1 ? mf_skip(m, pd1) : -1; if (q >= 0) { const char *f = (const char *) l->gate + (size_t) (i0 + q) * gb; for (size_t z = 0; z < gb; z += 64) _mm_prefetch(f + z, _MM_HINT_T0); }
            for (int t = 0; t < nt; t++) { if (!(hit[t] >> i & 1)) continue; float v; ggml_vec_dot_q2_K_q8_K(E, &v, 0, l->gate + (size_t) (i0 + i) * gb, 0, H.q8k + t * H.qs, 0, 1); if (v >= l->gt[i0 + i]) { gv[i][t] = v / (1 + expf(-v)); sel[t] |= 1ull << i; some |= 1ull << i; } }
        }
        for (uint64_t m = some; m; m &= m - 1) {
            const int k = __builtin_ctzll(m), i = i0 + k, q = pd2 ? mf_skip(m, pd2) : -1; if (q >= 0) { const char *f = (const char *) l->rows + (size_t) (i0 + q) * E; for (int z = 0; z < E; z += 64) _mm_prefetch(f + z, _MM_HINT_T0); }
            const uint8_t *rw = l->rows + (size_t) i * E;
            for (int t = 0; t < nt; t++) {
                if (!(sel[t] >> k & 1)) continue;
                row[t][ng[t]] = rw + E / 2; co[t][ng[t]++] = (gv[k][t] * l->tu[i] * mf_dot(rw, E, H.xq + (size_t) t * E, H.xs + t * nb, H.off[t]) - l->mean[i]) * l->td[i];
                if (ng[t] == MF_GROUP) { mf_add(row[t], co[t], ng[t], E, Y + (size_t) t * (E + 32), &corr[t]); ng[t] = 0; } used++;
            }
        }
    }
    for (int t = 0; t < nt; t++) { if (ng[t]) mf_add(row[t], co[t], ng[t], E, Y + (size_t) t * (E + 32), &corr[t]); H.corr[ith][t] = corr[t]; }
    #pragma omp atomic
    H.kept += used;
    #pragma omp atomic
    H.cand += ncand;
    #pragma omp barrier
    const int step = (E / 16 + nth - 1) / nth * 16, e0 = MIN(E, ith * step), e1 = MIN(E, e0 + step);
    for (int t = 0; t < nt; t++) {
        float cs = 0, *o = out + (size_t) t * E; for (int k = 0; k < nth; k++) cs += H.corr[k][t]; const __m256 q = _mm256_set1_ps(cs);
        for (int e = e0; e < e1; e += 16) {
            __m256 v0 = _mm256_setzero_ps(), v1 = v0; for (int k = 0; k < nth; k++) { const float *y = H.y + ((size_t) k * MF_NT + t) * (E + 32) + e; v0 = _mm256_add_ps(v0, _mm256_load_ps(y)); v1 = _mm256_add_ps(v1, _mm256_load_ps(y + 8)); }
            _mm256_storeu_ps(o + e, _mm256_mul_ps(_mm256_add_ps(_mm256_sub_ps(v0, q), _mm256_loadu_ps(l->con + e)), _mm256_loadu_ps(l->out + e))); _mm256_storeu_ps(o + e + 8, _mm256_mul_ps(_mm256_add_ps(_mm256_sub_ps(v1, q), _mm256_loadu_ps(l->con + e + 8)), _mm256_loadu_ps(l->out + e + 8)));
        }
    }
#undef HX
}
// x: 入力 (nt 語 x E)、out: CPU の分の答え (同じ形)
void muse_hyb_run(int il, const float *x, int nt, float *out, int nth) {
    const hy_layer *l = &H.l[il]; nth = MIN(MAX(nth, 1), MF_THREADS); const int64_t t0 = ggml_time_us();
    for (int a = 0; a < nt; a += MF_NT) {
        const int n = MIN(MF_NT, nt - a); atomic_store(&H.chunk, 0);
        #pragma omp parallel num_threads(nth)
        hy_work(l, x + (size_t) a * H.E, n, out + (size_t) a * H.E, omp_get_thread_num(), omp_get_num_threads());
    }
    H.us += ggml_time_us() - t0; H.n1 += nt;
}
void muse_hyb_stat(double *v) { v[0] = (double) H.us; v[1] = (double) H.n1; v[2] = (double) H.kept; v[3] = (double) H.cand; H.us = H.n1 = H.kept = H.cand = 0; }

// GPU が計算していて CPU が休んでいる間に、次に使うものをキャッシュへ読み込んでおく。本番と同じ分け方なので、読んだ本人が使う。
// il: 0〜 は FFN の層 (見積もりの行列)、-1 は単語選び。kb: 読む量の上限 (全部で、0 なら全部)
static inline void mf_read(const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i += 64) _mm_prefetch((const char *) p + i, _MM_HINT_T0);
}
void muse_warm(int il, int nth, int kb) {
    if (nth < 1 || nth > MF_THREADS) return;
    if (il >= 0) {
        if (mf_state != 1 || il >= MF_LAYERS || !S.l[il].rows) return;
        const mf_layer *l = &S.l[il];
        const size_t E = S.E;
        #pragma omp parallel num_threads(nth)
        {
            const int ith = omp_get_thread_num();
            size_t left = kb > 0 ? (size_t) kb * 1024 / nth : (size_t) -1;
            if (l->r4) {
                const int g0 = l->r4 / MF_GROUP * ith / nth * MF_GROUP, g1 = l->r4 / MF_GROUP * (ith + 1) / nth * MF_GROUP;
                for (int g = g0; g < g1 && left > E; g++, left -= E) { mf_read(l->P4 + (size_t) g * (E / 2), E / 2); mf_read(l->M4 + (size_t) g * (E / 2), E / 2); }
            }
            for (int j = l->rank * ith / nth; j < l->rank * (ith + 1) / nth && left > 2 * E; j++, left -= 2 * E) { mf_read((const uint8_t *) l->P + (size_t) j * E, E); mf_read((const uint8_t *) l->M + (size_t) j * E, E); }
        }
    } else {
        if (mo_state != 1) return;
        const size_t use = (size_t) O.D * 4, bs = (size_t) O.D0 * 4;
        const int nb = kb > 0 ? MIN(O.V / 32, (int) ((size_t) kb * 1024 / use)) : O.V / 32;
        #pragma omp parallel num_threads(nth)
        {
            const int ith = omp_get_thread_num();
            __m256i x = _mm256_setzero_si256();
            for (int b = nb * ith / nth; b < nb * (ith + 1) / nth; b++) for (size_t i = 0; i < use; i += 64) x = _mm256_xor_si256(x, _mm256_loadu_si256((const __m256i *) (O.B + b * bs + i)));
            volatile int sink = _mm256_extract_epi32(x, 0);
            (void) sink;
        }
    }
}
#else
void muse_warm(int il, int nth, int kb) { (void) il; (void) nth; (void) kb; }
int muse_hyb_init(const char *path) { (void) path; return 0; }
int muse_hyb_split(int il) { (void) il; return -1; }
void muse_hyb_run(int il, const float *x, int nt, float *out, int nth) { (void) il; (void) x; (void) nt; (void) out; (void) nth; }
void muse_hyb_stat(double *v) { (void) v; }
int muse_ffn_try(const struct ggml_cgraph *g, int n, const struct ggml_compute_params *p) { (void) g; (void) n; (void) p; return 0; }
int muse_out_try(const struct ggml_tensor *d, const struct ggml_compute_params *p) { (void) d; (void) p; return 0; }
#endif
