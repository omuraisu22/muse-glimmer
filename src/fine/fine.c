#include "fine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>
#include <immintrin.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#define HEAD 64
#define OG 64
#define OU 896
#define OD 1728
#define STEP ((FN_F * 8 + (size_t) FN_F * FN_ROW + 4095) / 4096 * 4096)
fn_model FM;

static uint8_t * grab(size_t n) {
#ifdef _WIN32
    uint8_t * p = (uint8_t *) VirtualAlloc(0, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); SIZE_T lo = 0, hi = 0; if (!p) return 0;
    GetProcessWorkingSetSize(GetCurrentProcess(), &lo, &hi); SetProcessWorkingSetSize(GetCurrentProcess(), lo + n + ((SIZE_T) 16 << 20), hi + n + ((SIZE_T) 32 << 20)); if (!VirtualLock(p, n)) fprintf(stderr, "muse-fine: %zu MB を固定できませんでした\n", n >> 20);
    return p;
#else
    void * p = mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); return p == MAP_FAILED ? 0 : (uint8_t *) p;
#endif
}
int fn_open(const char * path) {
    FILE * f = fopen(path, "rb"); uint8_t h[4096]; if (!f) return 0;
    uint32_t v[5]; if (fread(h, 1, 4096, f) != 4096 || memcmp(h, "MUSEFIN1", 8)) { fclose(f); return 0; } memcpy(v, h + 8, 20); if (v[0] > 52 || v[1] != FN_E || v[2] != FN_F || v[3] != FN_ROW) { fclose(f); return 0; }
    for (uint32_t i = 0; i < v[0]; i++) {
        uint32_t l; float tau, dy; uint64_t at; memcpy(&l, h + 64 + 24 * i, 4); memcpy(&tau, h + 68 + 24 * i, 4); memcpy(&dy, h + 72 + 24 * i, 4); memcpy(&at, h + 80 + 24 * i, 8); if (l >= 64) { fclose(f); return 0; }
        uint8_t * p = grab(STEP); if (!p) { fclose(f); return 0; }
#ifdef _WIN32
        _fseeki64(f, (long long) at, SEEK_SET);
#else
        fseeko(f, (off_t) at, SEEK_SET);
#endif
        for (size_t g = 0; g < STEP; ) { const size_t want = STEP - g < ((size_t) 1 << 26) ? STEP - g : (size_t) 1 << 26, k = fread(p + g, 1, want, f); if (!k) break; g += k; }
        FM.cst[l] = (const float *) p; FM.rows[l] = p + FN_F * 8; FM.tau[l] = tau; FM.dy[l] = dy; FM.n++;
    }
    fclose(f); return FM.n;
}

// gate と up の 1bit の行と、入力 (int8) の掛け算。返り値: bit が 1 の列の入力の合計
static inline void dot1(const uint8_t * g, const uint8_t * u, const int8_t * y, int32_t * rg, int32_t * ru) {
    const __m256i sh = _mm256_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3), bm = _mm256_set1_epi64x((long long) 0x8040201008040201ull), one = _mm256_set1_epi8(1);
    __m256i a = _mm256_setzero_si256(), b = a, c = a, d = a;
#define BX(p, i) _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(*(const int *) ((p) + 4*(i))), sh), bm), bm)
    for (int i = 0; i < FN_E / 32; i += 2) {
        const __m256i y0 = _mm256_loadu_si256((const __m256i *) (y + 32*i)), y1 = _mm256_loadu_si256((const __m256i *) (y + 32*i + 32));
        a = _mm256_dpbusd_avx_epi32(a, one, _mm256_and_si256(y0, BX(g, i))); b = _mm256_dpbusd_avx_epi32(b, one, _mm256_and_si256(y1, BX(g, i + 1)));
        c = _mm256_dpbusd_avx_epi32(c, one, _mm256_and_si256(y0, BX(u, i))); d = _mm256_dpbusd_avx_epi32(d, one, _mm256_and_si256(y1, BX(u, i + 1)));
    }
    a = _mm256_add_epi32(a, b); c = _mm256_add_epi32(c, d); a = _mm256_hadd_epi32(a, c); a = _mm256_hadd_epi32(a, a);
    const __m128i r = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)); *rg = _mm_cvtsi128_si32(r); *ru = _mm_extract_epi32(r, 1);
}
// down の 2bit の行 4本 × 倍率 (int8) を、s16 に足す。s16 の並びは、32個ごとに [0-7 16-23][8-15 24-31]
static inline void axpy4(const uint8_t * const * r, const int8_t * q, int16_t * s) {
    const __m256i m3 = _mm256_set1_epi8(3), ma = _mm256_set1_epi16((short) ((uint8_t) q[0] | (uint16_t) (uint8_t) q[1] << 8)), mb = _mm256_set1_epi16((short) ((uint8_t) q[2] | (uint16_t) (uint8_t) q[3] << 8));
    for (int i = 0; i < FN_E / 128; i++) {
        const __m256i a = _mm256_loadu_si256((const __m256i *) (r[0] + 32*i)), b = _mm256_loadu_si256((const __m256i *) (r[1] + 32*i)), c = _mm256_loadu_si256((const __m256i *) (r[2] + 32*i)), d = _mm256_loadu_si256((const __m256i *) (r[3] + 32*i));
        __m256i * o = (__m256i *) (s + 128*i);
#define ST(k) do { const __m256i a_ = _mm256_and_si256(_mm256_srli_epi16(a, 2*k), m3), b_ = _mm256_and_si256(_mm256_srli_epi16(b, 2*k), m3), c_ = _mm256_and_si256(_mm256_srli_epi16(c, 2*k), m3), d_ = _mm256_and_si256(_mm256_srli_epi16(d, 2*k), m3); \
        o[2*k] = _mm256_add_epi16(o[2*k], _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpacklo_epi8(a_, b_), ma), _mm256_maddubs_epi16(_mm256_unpacklo_epi8(c_, d_), mb))); \
        o[2*k + 1] = _mm256_add_epi16(o[2*k + 1], _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpackhi_epi8(a_, b_), ma), _mm256_maddubs_epi16(_mm256_unpackhi_epi8(c_, d_), mb))); } while (0)
        ST(0); ST(1); ST(2); ST(3);
    }
}
static inline float silu(float x) { return x / (1.0f + expf(-x)); }
static inline void fetch(const uint8_t * p) { for (int k = 0; k < FN_ROW; k += 64) _mm_prefetch((const char *) p + k, _MM_HINT_T0); }

static void flush16(int16_t * s, float S, int sum, float * acc) {
    const __m256 k = _mm256_set1_ps(S), c = _mm256_set1_ps(-1.5f*S*sum);
    for (int i = 0; i < FN_E; i += 32) {
        __m256i * o = (__m256i *) (s + i); const __m256i a = _mm256_permute2x128_si256(o[0], o[1], 0x20), b = _mm256_permute2x128_si256(o[0], o[1], 0x31); o[0] = o[1] = _mm256_setzero_si256();  // a: 0-15、b: 16-31
#define AD(j, v) _mm256_storeu_ps(acc + i + 8*(j), _mm256_add_ps(_mm256_loadu_ps(acc + i + 8*(j)), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v)), k, c)))
        AD(0, _mm256_castsi256_si128(a)); AD(1, _mm256_extracti128_si256(a, 1)); AD(2, _mm256_castsi256_si128(b)); AD(3, _mm256_extracti128_si256(b, 1));
    }
}
#define GRP 80  // s16 があふれない数
void fn_part(const fn_job * q, int b, const int8_t * y, const int32_t * ys, float * acc, char * used) {
    const fn_ent * e = q->list + q->tab[b].at; const int n = (int) q->tab[b].n; const uint8_t * R = FM.rows[q->layer]; const float dy = FM.dy[q->layer]; static const uint8_t zero[FN_ROW] __attribute__((aligned(64)));
    int16_t s[FN_E] __attribute__((aligned(64))); memset(s, 0, sizeof s);
    for (int i = 0; i < n && i < 2; i++) fetch(R + (size_t) e[i].j * FN_ROW);
    for (int i = 0; i < n; ) {
        const int t = e[i].t; int m = 0; float h[GRP], mx = 0; const uint8_t * r[GRP + 3]; const int8_t * yt = y + (size_t) t * FN_E; const float ysum = (float) ys[t];
        for (; i < n && e[i].t == t && m < GRP; i++, m++) {
            if (i + 2 < n) fetch(R + (size_t) e[i + 2].j * FN_ROW);
            const uint8_t * p = R + (size_t) e[i].j * FN_ROW; const float * sc = (const float *) p; int32_t g, u; dot1(p + OG, p + OU, yt, &g, &u);
            const __m128 au = _mm_cvtph_ps(_mm_cvtsi32_si128((int) e[i].a | (int) e[i].u << 16)); const float a0 = _mm_cvtss_f32(au), u0 = _mm_cvtss_f32(_mm_movehdup_ps(au));
            const float a1 = a0 + sc[0]*dy*(2.0f*g - ysum), u1 = u0 + sc[1]*dy*(2.0f*u - ysum); h[m] = (silu(a1)*u1 - silu(a0)*u0)*sc[2]; mx = fmaxf(mx, fabsf(h[m])); r[m] = p + OD;
        }
        if (!(mx > 0)) continue;
        const float S = mx/127.0f, iS = 127.0f/mx; int8_t k[GRP + 3]; int sum = 0; for (int z = 0; z < m; z++) { k[z] = (int8_t) lrintf(h[z]*iS); sum += k[z]; } for (int z = m; z < m + 3; z++) { k[z] = 0; r[z] = zero; }
        for (int z = 0; z < m; z += 4) axpy4(r + z, k + z, s);
        flush16(s, S, sum, acc + (size_t) t * FN_E); used[t] = 1;
    }
}

// ---- 仕事の列。手のあいたスレッドが集まって、まとまりを順番に取り、終わったら足し合わせる。来るスレッドの数は決まっていなくてよい
#define QN 256
#define SL 26  // 足し合わせを分ける数 (256個ずつ)
static struct { fn_job q; atomic_ullong next, snext; atomic_int left, sleft; atomic_uint who; double t0; int32_t ys[FN_NT]; atomic_int ysd; } Q[QN];
static atomic_uint q_in, q_out;  // 入れた数、終わった数
static float * ACC[FN_TH]; static char USED[FN_TH][FN_NT];
// 仕事 n の次のまとまりを1つ取る。列の場所は使い回すので、番号もいっしょに確かめる (長く止まっていたスレッドが、別の仕事のものを取らないように)
static inline int take(atomic_ullong * c, uint32_t n, int lim) {
    unsigned long long v = atomic_load_explicit(c, memory_order_relaxed);
    for (;;) { if ((uint32_t) (v >> 16) != n || (int) (v & 0xffff) >= lim) return -1; if (atomic_compare_exchange_weak_explicit(c, &v, v + 1, memory_order_acq_rel, memory_order_relaxed)) return (int) (v & 0xffff); }
}
static double now_(void) {
#ifdef _WIN32
    static LARGE_INTEGER f; LARGE_INTEGER t; if (!f.QuadPart) QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t); return 1e6*(double) t.QuadPart/(double) f.QuadPart;
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec*1e6 + t.tv_nsec/1e3;
#endif
}
static double ST_[5];
void fn_stat(double * r) { memcpy(r, ST_, sizeof ST_); }
uint32_t fn_next(void) { return atomic_load_explicit(&q_in, memory_order_relaxed) + 1; }
void fn_push(const fn_job * q) {
    const uint32_t n = fn_next();
    while (n - atomic_load_explicit(&q_out, memory_order_acquire) > QN - 2) _mm_pause();
    Q[n % QN].q = *q; atomic_store(&Q[n % QN].next, (unsigned long long) n << 16); atomic_store(&Q[n % QN].left, FN_NB); atomic_store(&Q[n % QN].snext, (unsigned long long) n << 16); atomic_store(&Q[n % QN].sleft, SL); atomic_store(&Q[n % QN].who, 0); atomic_store(&Q[n % QN].ysd, 0); atomic_store_explicit(&q_in, n, memory_order_release);
}
int fn_busy(void) { return atomic_load_explicit(&q_in, memory_order_relaxed) != atomic_load_explicit(&q_out, memory_order_relaxed); }
void fn_idle(int ith) {
    const uint32_t n = atomic_load_explicit(&q_out, memory_order_acquire) + 1; if ((int32_t) (atomic_load_explicit(&q_in, memory_order_acquire) - n) < 0 || ith < 0 || ith >= FN_TH) return;
    const int z = n % QN; const fn_job * q = &Q[z].q; if (q->tab[0].seq != n) return;  // GPU がまだここまで来ていない
    if (atomic_load_explicit(&Q[z].sleft, memory_order_relaxed) <= 0) return;
    atomic_thread_fence(memory_order_acquire); const int nt = q->nt; int mine = 0;
    for (;;) {
        const int b = take(&Q[z].next, n, FN_NB); if (b < 0) break;
        if (!mine) {
            mine = 1; for (int i = 0; i < nt * FN_NB / 3; i++) while (q->ytag[i] != n) _mm_pause();
            if (b == 0) Q[z].t0 = now_();
            if (!ACC[ith]) ACC[ith] = (float *) grab((size_t) FN_NT * FN_E * 4); memset(USED[ith], 0, FN_NT); memset(ACC[ith], 0, (size_t) nt * FN_E * 4); atomic_fetch_or_explicit(&Q[z].who, 1u << ith, memory_order_release);
            for (int t = 0; t < nt; t++) { __m256i s = _mm256_setzero_si256(); const __m256i o = _mm256_set1_epi8(1); for (int i = 0; i < FN_E; i += 32) s = _mm256_dpbusd_avx_epi32(s, o, _mm256_loadu_si256((const __m256i *) (q->y + (size_t) t * FN_E + i))); int32_t v[8]; _mm256_storeu_si256((__m256i *) v, s); Q[z].ys[t] = v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7]; }
        }
        while (q->tab[b].seq != n) _mm_pause();
        atomic_thread_fence(memory_order_acquire); fn_part(q, b, q->y, Q[z].ys, ACC[ith], USED[ith]); atomic_fetch_sub_explicit(&Q[z].left, 1, memory_order_acq_rel);
    }
    while (atomic_load_explicit(&Q[z].left, memory_order_acquire) > 0) { if (atomic_load_explicit(&q_out, memory_order_relaxed) + 1 != n) return; _mm_pause(); }
    const unsigned who = atomic_load_explicit(&Q[z].who, memory_order_acquire);
    for (;;) {
        const int s = take(&Q[z].snext, n, SL); if (s < 0) break;
        for (int t = 0; t < nt; t++) { float * o = q->out + (size_t) t * FN_E + s * 256; memset(o, 0, 1024); for (int w = 0; w < FN_TH; w++) if ((who >> w & 1) && USED[w][t]) { const float * a = ACC[w] + (size_t) t * FN_E + s * 256; for (int i = 0; i < 256; i += 8) _mm256_storeu_ps(o + i, _mm256_add_ps(_mm256_loadu_ps(o + i), _mm256_loadu_ps(a + i))); } }
        if (atomic_fetch_sub_explicit(&Q[z].sleft, 1, memory_order_acq_rel) == 1) {
            _mm_sfence(); *q->done = n; { double k = 0; for (int b = 0; b < FN_NB; b++) k += q->tab[b].n; ST_[0] += 1; ST_[1] += k; ST_[2] += nt; ST_[3] += now_() - Q[z].t0; ST_[4] += _mm_popcnt_u32(who); } atomic_store_explicit(&q_out, n, memory_order_release); }
    }
}
