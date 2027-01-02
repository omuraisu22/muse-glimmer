#include "part.h"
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
pt_model PM;
static size_t up_(size_t x) { return (x + 4095) & ~(size_t) 4095; }
void * pt_grab(size_t n) {
#ifdef _WIN32
    uint8_t * p = (uint8_t *) VirtualAlloc(0, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); SIZE_T lo = 0, hi = 0; if (!p) return 0;
    GetProcessWorkingSetSize(GetCurrentProcess(), &lo, &hi); SetProcessWorkingSetSize(GetCurrentProcess(), lo + n + ((SIZE_T) 16 << 20), hi + n + ((SIZE_T) 32 << 20)); if (!VirtualLock(p, n)) fprintf(stderr, "muse-part: %zu MB を固定できませんでした\n", n >> 20);
    return p;
#else
    void * p = mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); return p == MAP_FAILED ? 0 : p;
#endif
}
// ファイル: 見出し 4096 バイト (MUSEPRT1, u32 層の数・E・F・はじめの層、48バイト × 層 {u32 層, nc; f32 dy, cut; u64 場所; u32 nr})。層の中: sg su sd bu bd (float、nc 個ずつ)、od (E 個)、4096 の倍数から gate・up・down の行 (それぞれ 4096 の倍数から)
// nr があれば、そのうしろに「あと足し」: sp sm (nr 個ずつ)、om bm (E 個ずつ)、4096 の倍数から 縮める行・広げる行
static size_t o_g(size_t n) { return up_((5*n + PT_E)*4); }
static size_t o_r(size_t n) { return up_(n*PT_RB); }
static size_t o_s(size_t r) { return r ? up_((2*r + 2*PT_E)*4) : 0; }
int pt_open(const char * path) {
    FILE * f = fopen(path, "rb"); uint8_t h[4096]; uint32_t v[4]; if (!f) return 0;
    if (fread(h, 1, 4096, f) != 4096 || memcmp(h, "MUSEPRT1", 8)) { fclose(f); return 0; } memcpy(v, h + 8, 16); if (v[0] > 52 || v[1] != PT_E || v[2] != PT_F) { fclose(f); return 0; }
    PM.first = (int) v[3];
    for (uint32_t i = 0; i < v[0]; i++) {
        struct { uint32_t l, n; float dy, cut; uint64_t at; uint32_t no[6]; } r; memcpy(&r, h + 64 + 48*i, 48); if (r.l >= 64 || r.n > PT_F || r.n % 64 || r.no[0] > PT_E || r.no[0] % 8) { fclose(f); return 0; }
        const size_t n = r.n, R = r.no[0], step = o_g(n) + 3*o_r(n) + o_s(R) + 2*o_r(R); uint8_t * p = (uint8_t *) pt_grab(step); if (!p) { fclose(f); return 0; }
#ifdef _WIN32
        _fseeki64(f, (long long) r.at, SEEK_SET);
#else
        fseeko(f, (off_t) r.at, SEEK_SET);
#endif
        for (size_t g = 0; g < step; ) { const size_t want = step - g < ((size_t) 1 << 26) ? step - g : (size_t) 1 << 26, k = fread(p + g, 1, want, f); if (!k) { fclose(f); return 0; } g += k; }
        const int l = (int) r.l; const float * s = (const float *) p; PM.sg[l] = s; PM.su[l] = s + n; PM.sd[l] = s + 2*n; PM.bu[l] = s + 3*n; PM.bd[l] = s + 4*n; PM.od[l] = s + 5*n; PM.g[l] = p + o_g(n); PM.u[l] = PM.g[l] + o_r(n); PM.d[l] = PM.u[l] + o_r(n); PM.dy[l] = r.dy; PM.cut[l] = r.cut; PM.nc[l] = (int) n; PM.n++;
        if (R) { const uint8_t * q = PM.d[l] + o_r(n); s = (const float *) q; PM.sp[l] = s; PM.sm[l] = s + R; PM.om[l] = s + 2*R; PM.bm[l] = s + 2*R + PT_E; PM.P[l] = q + o_s(R); PM.M[l] = PM.P[l] + o_r(R); PM.nr[l] = (int) R; }
    }
    fclose(f); return PM.n;
}

#define DP _mm256_dpbusd_avx_epi32
#define LD(p) _mm256_loadu_si256((const __m256i *) (p))
static inline int hsum(__m256i a) { const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)), t = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e)); return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xb1))); }
// 4bit の行 (0〜15) と入力 (int8) の掛け算
static inline int dot4(const uint8_t * w, const int8_t * y) {
    const __m256i m = _mm256_set1_epi8(15); __m256i a = _mm256_setzero_si256(), b = a, c = a, d = a;
    for (int i = 0; i < PT_E/128; i++, w += 64, y += 128) {
        const __m256i p = LD(w), q = LD(w + 32);
        a = DP(a, _mm256_and_si256(p, m), LD(y)); b = DP(b, _mm256_and_si256(_mm256_srli_epi16(p, 4), m), LD(y + 32)); c = DP(c, _mm256_and_si256(q, m), LD(y + 64)); d = DP(d, _mm256_and_si256(_mm256_srli_epi16(q, 4), m), LD(y + 96));
    }
    return hsum(_mm256_add_epi32(_mm256_add_epi32(a, b), _mm256_add_epi32(c, d)));
}
// 4語まとめて
static inline void dot4x4(const uint8_t * w, const int8_t * y, int * o) {
    const __m256i m = _mm256_set1_epi8(15); __m256i a[4], b[4]; for (int t = 0; t < 4; t++) a[t] = b[t] = _mm256_setzero_si256();
    for (int i = 0; i < PT_E/128; i++, w += 64, y += 128) {
        const __m256i p = LD(w), q = LD(w + 32), p0 = _mm256_and_si256(p, m), p1 = _mm256_and_si256(_mm256_srli_epi16(p, 4), m), q0 = _mm256_and_si256(q, m), q1 = _mm256_and_si256(_mm256_srli_epi16(q, 4), m);
#pragma GCC unroll 4
        for (int t = 0; t < 4; t++) { const int8_t * z = y + (size_t) t*PT_E; a[t] = DP(DP(a[t], p0, LD(z)), q0, LD(z + 64)); b[t] = DP(DP(b[t], p1, LD(z + 32)), q1, LD(z + 96)); }
    }
    for (int t = 0; t < 4; t++) o[t] = hsum(_mm256_add_epi32(a[t], b[t]));
}
static inline void dots(const uint8_t * w, const int8_t * y, int nt, int * o) { int t = 0; for (; t + 4 <= nt; t += 4) dot4x4(w, y + (size_t) t*PT_E, o + t); for (; t < nt; t++) o[t] = dot4(w, y + (size_t) t*PT_E); }
// down の行 4本 × 倍率 (int8) を s16 に足す。s16 の並びは、32個ごとに [0-7 16-23][8-15 24-31]
static inline void axpy4(const uint8_t * const * r, const int8_t * k, int16_t * s) {
    const __m256i m = _mm256_set1_epi8(15), ma = _mm256_set1_epi16((short) ((uint8_t) k[0] | (uint16_t) (uint8_t) k[1] << 8)), mb = _mm256_set1_epi16((short) ((uint8_t) k[2] | (uint16_t) (uint8_t) k[3] << 8)); __m256i * o = (__m256i *) s;
    for (int i = 0; i < PT_RB; i += 32, o += 4) {
        const __m256i a = LD(r[0] + i), b = LD(r[1] + i), c = LD(r[2] + i), d = LD(r[3] + i);
#define ST(j, x) do { const __m256i a_ = _mm256_and_si256(x(a), m), b_ = _mm256_and_si256(x(b), m), c_ = _mm256_and_si256(x(c), m), d_ = _mm256_and_si256(x(d), m); \
        o[j] = _mm256_add_epi16(o[j], _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpacklo_epi8(a_, b_), ma), _mm256_maddubs_epi16(_mm256_unpacklo_epi8(c_, d_), mb))); \
        o[j + 1] = _mm256_add_epi16(o[j + 1], _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_unpackhi_epi8(a_, b_), ma), _mm256_maddubs_epi16(_mm256_unpackhi_epi8(c_, d_), mb))); } while (0)
#define LO_(x) (x)
#define HI_(x) _mm256_srli_epi16(x, 4)
        ST(0, LO_); ST(2, HI_);
    }
}
static void flush16(int16_t * s, float S, int sum, float * acc) {
    const __m256 k = _mm256_set1_ps(S), c = _mm256_set1_ps(-8.0f*S*(float) sum);
    for (int i = 0; i < PT_E; i += 32) {
        __m256i * o = (__m256i *) (s + i); const __m256i a = _mm256_permute2x128_si256(o[0], o[1], 0x20), b = _mm256_permute2x128_si256(o[0], o[1], 0x31); o[0] = o[1] = _mm256_setzero_si256();  // a: 0-15、b: 16-31
#define AD(j, v) _mm256_storeu_ps(acc + i + 8*(j), _mm256_add_ps(_mm256_loadu_ps(acc + i + 8*(j)), _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v)), k, c)))
        AD(0, _mm256_castsi256_si128(a)); AD(1, _mm256_extracti128_si256(a, 1)); AD(2, _mm256_castsi256_si128(b)); AD(3, _mm256_extracti128_si256(b, 1));
    }
}
static inline float silu(float x) { return x/(1.0f + expf(-x)); }
static inline void fetch(const uint8_t * p, int a, int b) { for (int k = a; k < b; k += 64) _mm_prefetch((const char *) p + k, _MM_HINT_T0); }
#define CH 32  // 1回に取る部品の数の上限
static double ST_[8], ST2[2]; static atomic_llong nu_, nd_;
static const uint8_t mid_[PT_RB] __attribute__((aligned(64)));
// D の q 本の行 (ix 番目) に、語ごとの倍率 h を掛けて、acc (語数 × E) に足す
static void spread(const uint8_t * D, const int * ix, float (* h)[PT_NT], int q, int nt, float * acc) {
    int16_t s[PT_E] __attribute__((aligned(64))); memset(s, 0, sizeof s);
    for (int t = 0; t < nt; t++) {
        float mx = 0; for (int i = 0; i < q; i++) mx = fmaxf(mx, fabsf(h[i][t])); if (mx == 0) continue; const float S = mx/127.0f, iS = 127.0f/mx; int8_t k[CH + 3]; const uint8_t * r[CH + 3]; int z = 0;
        for (int i = 0; i < q; i++) { const int v = (int) lrintf(h[i][t]*iS); if (v) { k[z] = (int8_t) v; r[z++] = D + (size_t) ix[i]*PT_RB; } } while (z & 3) { k[z] = 0; r[z++] = mid_; } int sum = 0, ab = 0;
        for (int i = 0; i < z; i += 4) {
            const int a4 = abs(k[i]) + abs(k[i + 1]) + abs(k[i + 2]) + abs(k[i + 3]); if (ab + a4 > 2184) { flush16(s, S, sum, acc + (size_t) t*PT_E); sum = ab = 0; }  // 15 × 2184 < 32768
            if (!t && i + 8 < z) { fetch(r[i + 4], 0, PT_RB); fetch(r[i + 5], 0, PT_RB); fetch(r[i + 6], 0, PT_RB); fetch(r[i + 7], 0, PT_RB); }
            axpy4(r + i, k + i, s); ab += a4; sum += k[i] + k[i + 1] + k[i + 2] + k[i + 3];
        }
        flush16(s, S, sum, acc + (size_t) t*PT_E);
    }
}
// 部品 p から n個 (CH 以下) を計算して、acc (語数 × E) に足す
static void chunk(int l, int p, int n, int nt, const int8_t * y, const int * ys, float * acc) {
    const float dy = PM.dy[l], cut = PM.cut[l], * sg = PM.sg[l] + p, * su = PM.su[l] + p, * sd = PM.sd[l] + p, * bu = PM.bu[l] + p, * bd = PM.bd[l] + p; const uint8_t * G = PM.g[l] + (size_t) p*PT_RB, * U = PM.u[l] + (size_t) p*PT_RB, * D = PM.d[l] + (size_t) p*PT_RB;
    float h[CH][PT_NT]; int ix[CH], m = 0, o[PT_NT];
    for (int j = 0; j < n; j++) {
        dots(G + (size_t) j*PT_RB, y, nt, o); float mx = 0; for (int t = 0; t < nt; t++) { h[m][t] = silu(sg[j]*dy*(float) (o[t] - 8*ys[t])); mx = fmaxf(mx, fabsf(h[m][t])); }
        if (mx*bu[j] >= cut) { ix[m++] = j; if (m <= 2) fetch(U + (size_t) j*PT_RB, 0, PT_RB); }
    }
    int q = 0; atomic_fetch_add_explicit(&nu_, m, memory_order_relaxed);
    for (int i = 0; i < m; i++) {
        const int j = ix[i]; if (i + 2 < m) fetch(U + (size_t) ix[i + 2]*PT_RB, 0, PT_RB);
        dots(U + (size_t) j*PT_RB, y, nt, o); float mx = 0; for (int t = 0; t < nt; t++) { h[q][t] = h[i][t]*su[j]*dy*(float) (o[t] - 8*ys[t]); mx = fmaxf(mx, fabsf(h[q][t])); }
        if (mx*bd[j] >= cut) { ix[q++] = j; if (q <= 4) fetch(D + (size_t) j*PT_RB, 0, PT_RB); }
    }
    atomic_fetch_add_explicit(&nd_, q, memory_order_relaxed); if (!q) return; for (int i = 0; i < q; i++) for (int t = 0; t < nt; t++) h[i][t] *= sd[ix[i]];
    spread(D, ix, h, q, nt, acc);
}
// 「あと足し」の p 番目から n個 (CH 以下)
static void chunk2(int l, int p, int n, int nt, const int8_t * y, const int * ys, float * acc) {
    const float dy = PM.dy[l], * sp = PM.sp[l] + p, * sm = PM.sm[l] + p; const uint8_t * P = PM.P[l] + (size_t) p*PT_RB; float h[CH][PT_NT]; int ix[CH], o[PT_NT];
    for (int j = 0; j < n; j++) { dots(P + (size_t) j*PT_RB, y, nt, o); ix[j] = j; for (int t = 0; t < nt; t++) h[j][t] = sp[j]*dy*(float) (o[t] - 8*ys[t])*sm[j]; }
    spread(PM.M[l] + (size_t) p*PT_RB, ix, h, n, nt, acc);
}

// ---- 仕事の列 (src/fine/fine.c と同じ決まり)。GPU が知らせを書いたら、手のあいたスレッドが集まって、部品を少しずつ取り、終わったら足し合わせる
#define QN 64
#define SL 26
static struct { atomic_ullong cur, snext; char p0[48]; atomic_int got; char p1[60]; atomic_int sleft; atomic_uint who; double t0; char p2[48]; } Q[QN][2] __attribute__((aligned(64)));  // [0]: 部品、[1]: あと足し
static atomic_uint q_out __attribute__((aligned(64))); static uint8_t * HO; static pt_bell * BE; static float * ACC[PT_TH][2];
static double now_(void) {
#ifdef _WIN32
    static LARGE_INTEGER f; LARGE_INTEGER t; if (!f.QuadPart) QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t); return 1e6*(double) t.QuadPart/(double) f.QuadPart;
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec*1e6 + t.tv_nsec/1e3;
#endif
}
static void ready(uint32_t n) { const int z = n % QN; for (int k = 0; k < 2; k++) { atomic_store(&Q[z][k].got, 0); atomic_store(&Q[z][k].who, 0); atomic_store(&Q[z][k].snext, (unsigned long long) n << 32); atomic_store(&Q[z][k].cur, (unsigned long long) n << 32); atomic_store(&Q[z][k].sleft, SL); } }
void pt_stat(double * r) { memcpy(r, ST_, sizeof ST_); r[4] = (double) atomic_load(&nu_); r[5] = (double) atomic_load(&nd_); r[8] = ST2[0]; r[9] = ST2[1]; }
void pt_start(uint8_t * host, pt_bell * bell) { HO = host; ready(1); atomic_store(&q_out, 0); BE = bell; }
int pt_busy(void) { const uint32_t n = atomic_load_explicit(&q_out, memory_order_relaxed) + 1; return BE && BE[n % PT_BELL].seq == n; }
static inline int take(atomic_ullong * c, uint32_t n, int lim, int lo, int hi, int div, int * sz) {
    unsigned long long v = atomic_load_explicit(c, memory_order_relaxed);
    for (;;) { const int p = (int) (uint32_t) v; if ((uint32_t) (v >> 32) != n || p >= lim) return -1; int k = (lim - p)/div & ~7; k = k < lo ? lo : k > hi ? hi : k; if (k > lim - p) k = lim - p; *sz = k; if (atomic_compare_exchange_weak_explicit(c, &v, v + (unsigned) k, memory_order_acq_rel, memory_order_relaxed)) return p; }
}
#define GONE (atomic_load_explicit(&q_out, memory_order_relaxed) + 1 != n)
// 仕事がないあいだ、知らせの場所を見張りながら、ほんの少し (約1.5us) 浅く眠る。空回りの電力を減らして、計算するときのクロックに回すため。CPU に命令 (WAITPKG) がなければ何もしない
int pt_nap = 4000; static volatile uint64_t last_;  // last_: 最後の仕事が終わった時刻。会話が止まってしばらくしたら眠らない (ggml のスレッドが、数を数えて寝るのをじゃましないように)
static int waitpkg(void) { static int w = -1; if (w < 0) { unsigned a = 7, b = 0, c = 0, d = 0; __asm__ volatile ("cpuid" : "+a"(a), "=b"(b), "+c"(c), "=d"(d)); w = c >> 5 & 1; } return w; }
__attribute__((target("waitpkg"))) static void nap(const volatile uint32_t * p, uint32_t n) { if (pt_nap <= 0 || !waitpkg() || __rdtsc() - last_ > 200000000ull) return; _umonitor((void *) (uintptr_t) p); if (*p != n) _umwait(0, __rdtsc() + (unsigned) pt_nap); }
// 足し合わせ。k 0: 部品、1: あと足し。最後の1つを終えたスレッドが、終わりの印を書く。返り値: 1つでも受け持ったか
static int gather(uint32_t n, int l, int nt, int k, uint8_t * H) {
    const int z = n % QN; const pt_lay L = pt_layout(nt); float * out = (float *) (H + (k ? L.out2 : L.out)); const float * od = k ? PM.om[l] : PM.od[l], * b = PM.bm[l]; const unsigned who = atomic_load_explicit(&Q[z][k].who, memory_order_acquire); int p, sz, r = 0;
    while ((p = take(&Q[z][k].snext, n, SL, 1, 1, 1 << 20, &sz)) >= 0) {
        r = 1;
        for (int t = 0; t < nt; t++) {
            __m256 a[32]; for (int i = 0; i < 32; i++) a[i] = _mm256_setzero_ps(); for (int w = 0; w < PT_TH; w++) if (who >> w & 1) { const float * c = ACC[w][k] + (size_t) t*PT_E + p*256; for (int i = 0; i < 32; i++) a[i] = _mm256_add_ps(a[i], _mm256_loadu_ps(c + 8*i)); }
            float * o = out + (size_t) t*PT_E + p*256; for (int i = 0; i < 32; i++) { __m256 v = _mm256_mul_ps(a[i], _mm256_loadu_ps(od + p*256 + 8*i)); if (k) v = _mm256_add_ps(v, _mm256_loadu_ps(b + p*256 + 8*i)); _mm256_storeu_ps(o + 8*i, v); }
        }
        if (atomic_fetch_sub_explicit(&Q[z][k].sleft, 1, memory_order_acq_rel) != 1) continue;
        _mm_sfence(); *(volatile uint32_t *) (H + (k ? L.done2 : L.done)) = n; last_ = __rdtsc(); const double us = now_(); static double end_;
        if (!k) { const double d = us - Q[z][0].t0; end_ = us; ST_[0] += 1; ST_[1] += nt; ST_[2] += d; ST_[3] += _mm_popcnt_u32(who); if (nt == 1) { ST_[6] += 1; ST_[7] += d; } } else if (nt == 1) { ST2[0] += 1; ST2[1] += us - end_; }
        if (k || !PM.nr[l]) { ready(n + 1); atomic_store_explicit(&q_out, n, memory_order_release); }
    }
    return r;
}
void pt_idle(int ith) {
    if (!BE || ith < 0 || ith >= PT_TH) return;
    const uint32_t n = atomic_load_explicit(&q_out, memory_order_acquire) + 1; const pt_bell * be = BE + n % PT_BELL; if (be->seq != n) { nap(&be->seq, n); return; }  // GPU がまだここまで来ていない
    atomic_thread_fence(memory_order_acquire); const int z = n % QN; const uint32_t job = be->job; const int l = job & 255, nt = job >> 8; if (l >= 64 || nt < 1 || nt > PT_NT || !PM.nc[l]) return;
    const int N[2] = { PM.nc[l], PM.nr[l] }; if (atomic_load_explicit(&Q[z][N[1] > 0].sleft, memory_order_relaxed) <= 0) return;
    const pt_lay L = pt_layout(nt); uint8_t * H = HO + (size_t) (l % PT_RG)*pt_layout(PT_NT).size; const volatile uint32_t * tag = (const volatile uint32_t *) (H + L.tag); const int8_t * y = (const int8_t *) (H + L.y); int mine[2] = { 0, 0 }, know = 0, sz, p, ys[PT_NT];
    for (int i = 0; i < nt*26; i++) while (tag[i] != n) { if (GONE) return; _mm_pause(); }
    atomic_thread_fence(memory_order_acquire);
    for (;;) {  // 部品 → (全部終わったら) 足し合わせ → 手があいたら、あと足し → その足し合わせ。部品のほうを、いつも先にする
        int k = 0; p = take(&Q[z][0].cur, n, N[0], 8, nt > 8 ? 16 : CH, 28, &sz);
        if (p < 0) {
            const int s0 = atomic_load_explicit(&Q[z][0].sleft, memory_order_acquire); if (s0 > 0 && atomic_load_explicit(&Q[z][0].got, memory_order_acquire) >= N[0] && gather(n, l, nt, 0, H)) continue;
            if (!N[1]) { if (s0 <= 0 || GONE) return; _mm_pause(); continue; }
            k = 1; p = take(&Q[z][1].cur, n, N[1], 8, nt > 8 ? 16 : CH, 28, &sz);
            if (p < 0) { if (atomic_load_explicit(&Q[z][1].sleft, memory_order_acquire) <= 0 || GONE) return; if (s0 <= 0 && atomic_load_explicit(&Q[z][1].got, memory_order_acquire) >= N[1] && gather(n, l, nt, 1, H)) continue; _mm_pause(); continue; }
        }
        if (!know) { know = 1; for (int t = 0; t < nt; t++) { __m256i s = _mm256_setzero_si256(); const __m256i o = _mm256_set1_epi8(1); for (int i = 0; i < PT_E; i += 32) s = DP(s, o, LD(y + (size_t) t*PT_E + i)); ys[t] = hsum(s); } }
        if (!mine[k]) { mine[k] = 1; if (!p) Q[z][k].t0 = now_(); if (!ACC[ith][k]) ACC[ith][k] = (float *) pt_grab((size_t) PT_NT*PT_E*4); memset(ACC[ith][k], 0, (size_t) nt*PT_E*4); atomic_fetch_or_explicit(&Q[z][k].who, 1u << ith, memory_order_release); }
        (k ? chunk2 : chunk)(l, p, sz, nt, y, ys, ACC[ith][k]); atomic_fetch_add_explicit(&Q[z][k].got, sz, memory_order_acq_rel);
    }
}
