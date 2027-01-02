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
#define OG 64
#define OU 1728
// 層ごとの並び (行の数 nr、ne): cst (float 2つずつ)、freq と te (float)、perm と ix (16bit)、前半の行、後半の行、down の足りない分の行 (ne 本)。どれも 4096 の倍数から始まる
static size_t up_(size_t x) { return (x + 4095) & ~(size_t) 4095; }
static size_t o_perm(size_t nr) { return up_(nr * 16); }
static size_t o_ra(size_t nr) { return o_perm(nr) + up_(nr * 4); }
static size_t o_rd(size_t nr) { return o_ra(nr) + up_(nr * FN_RA); }
static size_t o_re(size_t nr) { return o_rd(nr) + up_(nr * FN_RD); }
static size_t o_end(size_t nr, size_t ne) { return o_re(nr) + up_(ne * FN_RD); }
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
    uint32_t v[5]; if (fread(h, 1, 4096, f) != 4096 || memcmp(h, "MUSEFIN4", 8)) { fclose(f); return 0; } memcpy(v, h + 8, 20); if (v[0] > 52 || v[1] != FN_E || v[2] != FN_F || v[3] != FN_RA + FN_RD) { fclose(f); return 0; }
    FM.first = (int) v[4];
    for (uint32_t i = 0; i < v[0]; i++) {
        struct { uint32_t l; float tau, dy, cut; uint32_t nr, ne; uint64_t at; float cut2; uint32_t no[3]; } r; memcpy(&r, h + 64 + 48 * i, 48); const uint32_t l = r.l, nr = r.nr; const uint64_t at = r.at; if (l >= 64 || nr > FN_F || nr % 256 || r.ne > nr) { fclose(f); return 0; }
        const size_t step = o_end(nr, r.ne); uint8_t * p = grab(step); if (!p) { fclose(f); return 0; }
#ifdef _WIN32
        _fseeki64(f, (long long) at, SEEK_SET);
#else
        fseeko(f, (off_t) at, SEEK_SET);
#endif
        for (size_t g = 0; g < step; ) { const size_t want = step - g < ((size_t) 1 << 26) ? step - g : (size_t) 1 << 26, k = fread(p + g, 1, want, f); if (!k) break; g += k; }
        FM.nb[l] = (int) nr/256; FM.cst[l] = (const float *) p; FM.freq[l] = (const float *) p + 2*nr; FM.te[l] = FM.freq[l] + nr; FM.perm[l] = (const uint16_t *) (p + o_perm(nr)); FM.ix[l] = FM.perm[l] + nr; FM.re[l] = r.ne ? p + o_re(nr) : 0; FM.cut2[l] = r.cut2; for (uint32_t k = 0; k < nr; k++) if (FM.ix[l][k] != 0xffff && FM.ix[l][k] >= r.ne) { fclose(f); return 0; } FM.ra[l] = p + o_ra(nr); FM.rd[l] = p + o_rd(nr); FM.tau[l] = r.tau; FM.dy[l] = r.dy; FM.cut[l] = r.cut; FM.n++;
    }
    fclose(f); return FM.n;
}

// gate と up の 2bit の行 (0〜3) と、入力 (int8) の掛け算。1つの行は、128個ごとに32バイト。32k+b 番目の重み → b バイト目の 2k bit 目
static inline void dot2(const uint8_t * g, const uint8_t * u, const int8_t * y, int32_t * rg, int32_t * ru) {
    const __m256i m3 = _mm256_set1_epi8(3); __m256i a = _mm256_setzero_si256(), b = a, c = a, d = a;
    for (int i = 0; i < FN_E / 128; i++) {
        const __m256i G = _mm256_loadu_si256((const __m256i *) (g + 32*i)), U = _mm256_loadu_si256((const __m256i *) (u + 32*i)), y0 = _mm256_loadu_si256((const __m256i *) (y + 128*i)), y1 = _mm256_loadu_si256((const __m256i *) (y + 128*i + 32)), y2 = _mm256_loadu_si256((const __m256i *) (y + 128*i + 64)), y3 = _mm256_loadu_si256((const __m256i *) (y + 128*i + 96));
#define Q2(x, k) _mm256_and_si256(_mm256_srli_epi16(x, 2*k), m3)
        a = _mm256_dpbusd_avx_epi32(a, Q2(G, 0), y0); b = _mm256_dpbusd_avx_epi32(b, Q2(G, 1), y1); a = _mm256_dpbusd_avx_epi32(a, Q2(G, 2), y2); b = _mm256_dpbusd_avx_epi32(b, Q2(G, 3), y3);
        c = _mm256_dpbusd_avx_epi32(c, Q2(U, 0), y0); d = _mm256_dpbusd_avx_epi32(d, Q2(U, 1), y1); c = _mm256_dpbusd_avx_epi32(c, Q2(U, 2), y2); d = _mm256_dpbusd_avx_epi32(d, Q2(U, 3), y3);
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
static inline void fetch(const uint8_t * p, int a, int b) { for (int k = a; k < b; k += 64) _mm_prefetch((const char *) p + k, _MM_HINT_T0); }

static void flush16(int16_t * s, float S, int sum, float * acc) {
    const __m256 k = _mm256_set1_ps(S), c = _mm256_set1_ps(-1.5f*S*sum);
    for (int i = 0; i < FN_E; i += 32) {
        __m256i * o = (__m256i *) (s + i); const __m256i a = _mm256_permute2x128_si256(o[0], o[1], 0x20), b = _mm256_permute2x128_si256(o[0], o[1], 0x31); o[0] = o[1] = _mm256_setzero_si256();  // a: 0-15、b: 16-31
#define AD(j, v) _mm256_storeu_ps(acc + i + 8*(j), _mm256_add_ps(_mm256_loadu_ps(acc + i + 8*(j)), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v)), k, c)))
        AD(0, _mm256_castsi256_si128(a)); AD(1, _mm256_extracti128_si256(a, 1)); AD(2, _mm256_castsi256_si128(b)); AD(3, _mm256_extracti128_si256(b, 1));
    }
}
// ---- 先回り: GPU が gate と up を計算しているあいだ、CPU は入力 y をもう持っているので、よく選ばれる行から順に、足りない分 (y との掛け算) を計算しておく。選ばれたら、その答えを使う
//   何語かまとめて計算するときは、1本の行を読んだら、全部の語の分をいっしょに計算する (時間のほとんどは、行をメモリから読む時間なので、語がふえてもあまり変わらない)
#define PP 8  // 1回に取る行の数
int fn_ahead = 1 << 30;
#define PT 8  // 先回りする語の数の上限
static int32_t PG[4][PT][FN_F], PU[4][PT][FN_F]; static volatile uint32_t PF[4][FN_F / PP + 1];  // 答えと、計算し終わった仕事の番号。場所は仕事の番号 % 4 で分ける (長く止まっていたスレッドが、あとの仕事の答えを上書きしないように)

#define GRP 80  // s16 があふれない数
// まず gate と up の足りない分を計算して、出力の直しが大きい部品だけ、down の行を読んで足す
void fn_part(int layer, const fn_ent * e, int n, const int8_t * y, const int32_t * ys, float * acc, char * used, uint32_t pre) {
    const uint8_t * R = FM.ra[layer], * D = FM.rd[layer], * X = FM.re[layer]; const uint16_t * ix = FM.ix[layer]; const float * te = FM.te[layer], cut2 = FM.cut2[layer]; const float dy = FM.dy[layer], cut = FM.cut[layer]; static const uint8_t zero[1664] __attribute__((aligned(64)));
    int16_t s[FN_E] __attribute__((aligned(64))); memset(s, 0, sizeof s);
#define RW(i) (R + (size_t) e[i].j * FN_RA)
    const volatile uint32_t * pf = PF[pre & 3];
#define HAVE(i) (pre && pf[e[i].j / PP] == pre)
    for (int i = 0; i < n && i < 2; i++) if (!HAVE(i)) fetch(RW(i), 0, FN_RA);
    for (int i = 0; i < n; ) {
        const int t = e[i].t; const int32_t * pg = PG[pre & 3][t & (PT - 1)], * pu = PU[pre & 3][t & (PT - 1)]; int m = 0; float h[GRP], mx = 0; const uint8_t * r[GRP + 3]; const int8_t * yt = y + (size_t) t * FN_E; const float ysum = 1.5f * (float) ys[t];
        for (; i < n && e[i].t == t && m < GRP - 1; i++) {
            if (i + 2 < n && !HAVE(i + 2)) fetch(RW(i + 2), 0, FN_RA);
            const uint8_t * p = RW(i); const float * sc = (const float *) p; int32_t g, u; if (HAVE(i)) { atomic_thread_fence(memory_order_acquire); g = pg[e[i].j]; u = pu[e[i].j]; } else dot2(p + OG, p + OU, yt, &g, &u);
            const __m128 au = _mm_cvtph_ps(_mm_cvtsi32_si128((int) e[i].a | (int) e[i].u << 16)); const float a0 = _mm_cvtss_f32(au), u0 = _mm_cvtss_f32(_mm_movehdup_ps(au));
            const float a1 = a0 + sc[0]*dy*((float) g - ysum), u1 = u0 + sc[1]*dy*((float) u - ysum), s1 = silu(a1)*u1, d = (s1 - silu(a0)*u0)*sc[2], w = fabsf(d);
            if (w > cut) { h[m] = d; mx = fmaxf(mx, w); r[m] = D + (size_t) e[i].j * FN_RD; fetch(r[m++], 0, FN_RD); }
            if (X && ix[e[i].j] != 0xffff) { const float q = s1*te[e[i].j], v = fabsf(q); if (v > cut2) { h[m] = q; mx = fmaxf(mx, v); r[m] = X + (size_t) ix[e[i].j] * FN_RD; fetch(r[m++], 0, FN_RD); } }  // GPU の down の誤差の分
        }
        if (!m) continue;
        const float S = mx/127.0f, iS = 127.0f/mx; int8_t k[GRP + 3]; int sum = 0; for (int z = 0; z < m; z++) { k[z] = (int8_t) lrintf(h[z]*iS); sum += k[z]; } for (int z = m; z < m + 3; z++) { k[z] = 0; r[z] = zero; }
        for (int z = 0; z < m; z += 4) axpy4(r + z, k + z, s);
        flush16(s, S, sum, acc + (size_t) t * FN_E); used[t] = 1;
    }
}

// ---- 仕事の列。GPU が知らせを書いたら、手のあいたスレッドが集まって、リストを少しずつ取り、終わったら足し合わせる。来るスレッドの数は決まっていなくてよい
// 番号 n は GPU が数える (1から)。GPU の計算は録画して、そのままくり返し再生されるので (CUDA graph)、番号や場所を、計算を始めるときの CPU から渡すことはできない
#define QN 64
#define SL 26  // 足し合わせを分ける数 (256個ずつ)
static struct { atomic_ullong cur, snext, pcur; atomic_int lost; char p0[36]; atomic_int got; char p1[60]; atomic_int sleft; atomic_uint who; double t0; char p2[48]; } Q[QN] __attribute__((aligned(64)));
static atomic_uint q_out __attribute__((aligned(64)));  // 終わった数
static uint8_t * HO; static fn_bell * BE; static volatile uint32_t * AR; int fn_hard = 1;
static float * ACC[FN_TH]; static char USED[FN_TH][FN_NT];
static double ST_[11];
static double now_(void) {
#ifdef _WIN32
    static LARGE_INTEGER f; LARGE_INTEGER t; if (!f.QuadPart) QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t); return 1e6*(double) t.QuadPart/(double) f.QuadPart;
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec*1e6 + t.tv_nsec/1e3;
#endif
}
static void ready(uint32_t n) { const int z = n % QN; atomic_store(&Q[z].got, 0); atomic_store(&Q[z].lost, 0); atomic_store(&Q[z].sleft, SL); atomic_store(&Q[z].who, 0); atomic_store(&Q[z].snext, (unsigned long long) n << 32); atomic_store(&Q[z].pcur, (unsigned long long) n << 32); atomic_store(&Q[z].cur, (unsigned long long) n << 32); }
void fn_stat(double * r) { memcpy(r, ST_, sizeof ST_); }
void fn_start(uint8_t * host, fn_bell * bell) { HO = host; BE = bell; AR = (volatile uint32_t *) ((uint8_t *) bell + FN_HS) + 4; ready(1); atomic_store(&q_out, 0); }
int fn_busy(void) { const uint32_t n = atomic_load_explicit(&q_out, memory_order_relaxed) + 1; return BE && BE[n % FN_BELL].seq == n; }
// 仕事 n の続きを取る。場所は使い回すので、番号もいっしょに確かめる (長く止まっていたスレッドが、別の仕事のものを取らないように)。はじめは多めに、終わりに近づくほど少しずつ
static inline int take(atomic_ullong * c, uint32_t n, int lim, int lo, int hi, int * sz) {
    unsigned long long v = atomic_load_explicit(c, memory_order_relaxed);
    for (;;) { const int p = (int) (uint32_t) v; if ((uint32_t) (v >> 32) != n || p >= lim) return -1; int k = (lim - p) / 48; k = k < lo ? lo : k > hi ? hi : k; if (k > lim - p) k = lim - p; *sz = k; if (atomic_compare_exchange_weak_explicit(c, &v, v + (unsigned) k, memory_order_acq_rel, memory_order_relaxed)) return p; }
}
#define GONE (atomic_load_explicit(&q_out, memory_order_relaxed) + 1 != n)
void fn_idle(int ith) {
    if (!BE || ith < 0 || ith >= FN_TH) return;
    const uint32_t n = atomic_load_explicit(&q_out, memory_order_acquire) + 1; const fn_bell * be = BE + n % FN_BELL; if (be->seq != n) return;  // GPU がまだここまで来ていない
    const int z = n % QN; if (atomic_load_explicit(&Q[z].sleft, memory_order_relaxed) <= 0) return;
    atomic_thread_fence(memory_order_acquire); const uint32_t job = be->job; const int l = job & 255, nt = job >> 8; if (l >= 64 || nt < 1 || nt > FN_NT || !FM.nb[l]) return;
    const fn_lay L = fn_layout(nt); uint8_t * H = HO + (size_t) (l % FN_RG) * fn_layout(FN_NT).size; const fn_tab * tab = (const fn_tab *) (H + L.tab); const volatile uint32_t * tag = (const volatile uint32_t *) (H + L.tag); const fn_ent * list = (const fn_ent *) (H + L.list); const int8_t * y = (const int8_t *) (H + L.y); float * out = (float *) (H + L.out);
    int nb = 0, b0 = 0, at[2*FN_NB + 1], sz, p; const int nr = FM.nb[l]*256;
    for (int i = 0; i < nt*26; i++) while (tag[i] != n) { if (GONE) return; _mm_pause(); }
    atomic_thread_fence(memory_order_acquire);
    for (;;) {  // リストがそろうのを待つあいだ、先回り
        while (b0 < (nb ? nb : 1) && tab[b0].seq == n) { atomic_thread_fence(memory_order_acquire); if (!b0) { nb = (int) tab[0].nb; if (nb < 1 || nb > FN_NB) return; } b0++; }
        if (nb && b0 == nb) break;
        if (GONE) return;
        if (nt > PT || (p = take(&Q[z].pcur, n, nr < fn_ahead ? nr : fn_ahead & ~(PP - 1), PP, PP, &sz)) < 0) { _mm_pause(); continue; }
        const uint8_t * r = FM.ra[l] + (size_t) p * FN_RA; for (int k = 0; k < sz; k++, r += FN_RA) { if (k + 2 < sz) fetch(r + 2*FN_RA, 0, FN_RA); for (int t = 0; t < nt; t++) dot2(r + OG, r + OU, y + (size_t) t * FN_E, &PG[n & 3][t][p + k], &PU[n & 3][t][p + k]); }
        atomic_thread_fence(memory_order_release); PF[n & 3][p / PP] = n;
    }
    atomic_thread_fence(memory_order_acquire); at[0] = 0; for (int b = 0; b < nb; b++) at[b + 1] = at[b] + (int) (tab[b].n >> 16);  // 大事なものを先に、残りをあとに
    for (int b = 0; b < nb; b++) at[nb + b + 1] = at[nb + b] + (int) ((tab[b].n & 0xffff) - (tab[b].n >> 16));
    const int N = at[2*nb]; int mine = 0, b = 0; int32_t ys[FN_NT];
    while (!(fn_hard && *AR == n) && (p = take(&Q[z].cur, n, N, 8, nt == 1 ? 16 : 16*nt, &sz)) >= 0) {
        if (!mine) {
            mine = 1; if (p == 0) Q[z].t0 = now_();
            if (!ACC[ith]) { ACC[ith] = (float *) grab((size_t) FN_NT * FN_E * 4); }
            memset(USED[ith], 0, FN_NT); memset(ACC[ith], 0, (size_t) nt * FN_E * 4); atomic_fetch_or_explicit(&Q[z].who, 1u << ith, memory_order_release);
            for (int t = 0; t < nt; t++) { __m256i s = _mm256_setzero_si256(); const __m256i o = _mm256_set1_epi8(1); for (int i = 0; i < FN_E; i += 32) s = _mm256_dpbusd_avx_epi32(s, o, _mm256_loadu_si256((const __m256i *) (y + (size_t) t * FN_E + i))); int32_t v[8]; _mm256_storeu_si256((__m256i *) v, s); ys[t] = v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7]; }
        }
        if (p < at[b]) b = 0;
        for (int q = p; q < p + sz; ) { while (q >= at[b + 1]) b++; const int k = (p + sz < at[b + 1] ? p + sz : at[b + 1]) - q; fn_part(l, list + (b < nb ? tab[b].at : tab[b - nb].at + (tab[b - nb].n >> 16)) + (q - at[b]), k, y, ys, ACC[ith], USED[ith], nt <= PT ? n : 0); q += k; }
        atomic_fetch_add_explicit(&Q[z].got, sz, memory_order_acq_rel);
    }
    if (fn_hard && *AR == n) for (unsigned long long v = atomic_load(&Q[z].cur); (uint32_t) (v >> 32) == n && (int) (uint32_t) v < N; )  // 時間切れ。だれも取っていない分は、あきらめる
        if (atomic_compare_exchange_weak(&Q[z].cur, &v, (unsigned long long) n << 32 | (unsigned) N)) { const int k = N - (int) (uint32_t) v; atomic_store_explicit(&Q[z].lost, k, memory_order_relaxed); atomic_fetch_add_explicit(&Q[z].got, k, memory_order_acq_rel); break; }
    while (atomic_load_explicit(&Q[z].got, memory_order_acquire) < N) { if (GONE) return; _mm_pause(); }
    const unsigned who = atomic_load_explicit(&Q[z].who, memory_order_acquire);
    while ((p = take(&Q[z].snext, n, SL, 1, 1, &sz)) >= 0) {
        for (int t = 0; t < nt; t++) { float * o = out + (size_t) t * FN_E + p * 256; memset(o, 0, 1024); for (int w = 0; w < FN_TH; w++) if ((who >> w & 1) && USED[w][t]) { const float * a = ACC[w] + (size_t) t * FN_E + p * 256; for (int i = 0; i < 256; i += 8) _mm256_storeu_ps(o + i, _mm256_add_ps(_mm256_loadu_ps(o + i), _mm256_loadu_ps(a + i))); } }
        if (atomic_fetch_sub_explicit(&Q[z].sleft, 1, memory_order_acq_rel) == 1) {
            _mm_sfence(); *(volatile uint32_t *) (H + L.done) = n; ST_[0] += 1; ST_[1] += N; ST_[2] += nt; const double us = N ? now_() - Q[z].t0 : 0; const int lost = atomic_load(&Q[z].lost); ST_[3] += us; ST_[6] += lost; if (nt == 1) { ST_[7] += 1; ST_[8] += us; ST_[9] += N; ST_[10] += lost; } ST_[4] += _mm_popcnt_u32(who); ST_[5] += (double) (uint32_t) atomic_load_explicit(&Q[z].pcur, memory_order_relaxed); ready(n + 1); atomic_store_explicit(&q_out, n, memory_order_release); }
    }
}
