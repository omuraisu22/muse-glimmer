// GPU が1層の一部を計算している間に、CPU が残りを計算して足す。受け渡しの遅れと、止まらずに動くかを測る
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#include <stdatomic.h>
typedef int (__stdcall *F)();
typedef unsigned long long dp;
static HMODULE N; static void * g(const char * n) { void * p = (void *) GetProcAddress(N, n); if (!p) { printf("%s がありません\n", n); exit(1); } return p; }
#define CK(x) do { int e_ = (x); if (e_) { printf("CUDA %d: %s\n", e_, #x); exit(2); } } while (0)
static double now(void) { static LARGE_INTEGER f; LARGE_INTEGER t; if (!f.QuadPart) QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t); return 1e6*t.QuadPart/f.QuadPart; }
// ---- CPU の係
static int NT = 14; static atomic_int go_, left_; static const uint8_t * W; static size_t share, wsize; static atomic_size_t at_; static volatile uint64_t sink;
static void part(int i) {
    const size_t a = atomic_load(&at_) + share*i; __m256i s = _mm256_setzero_si256(); const uint8_t * p = W + a % (wsize - share);
    for (size_t k = 0; k < share; k += 128) { _mm_prefetch((const char *) p + k + 2048, _MM_HINT_T0); _mm_prefetch((const char *) p + k + 2112, _MM_HINT_T0); s = _mm256_add_epi64(s, _mm256_load_si256((const __m256i *) (p + k))); s = _mm256_xor_si256(s, _mm256_load_si256((const __m256i *) (p + k + 32))); s = _mm256_add_epi64(s, _mm256_load_si256((const __m256i *) (p + k + 64))); s = _mm256_xor_si256(s, _mm256_load_si256((const __m256i *) (p + k + 96))); }
    sink ^= _mm256_extract_epi64(s, 0);
}
static volatile uint32_t * G0, * H0; static atomic_int auto_, bar; static atomic_uint nseq;  // 自動で動く形: G0 = GPU がつける印、H0 = CPU がつける印
static void autorun(int i, uint32_t * my) {  // 次の印を待って、自分の分を計算し、最後の1人が印をつける
    const uint32_t want = *my + 1; while ((int32_t) (G0[0] - want) < 0) { _mm_pause(); if (!atomic_load_explicit(&auto_, memory_order_relaxed)) return; }
    const size_t a = ((size_t) want*NT + i)*share % (wsize - share)/64*64; __m256i s = _mm256_setzero_si256(); const uint8_t * p = W + a;
    for (size_t k = 0; k < share; k += 128) { _mm_prefetch((const char *) p + k + 2048, _MM_HINT_T0); _mm_prefetch((const char *) p + k + 2112, _MM_HINT_T0); s = _mm256_add_epi64(s, _mm256_load_si256((const __m256i *) (p + k))); s = _mm256_xor_si256(s, _mm256_load_si256((const __m256i *) (p + k + 32))); s = _mm256_add_epi64(s, _mm256_load_si256((const __m256i *) (p + k + 64))); s = _mm256_xor_si256(s, _mm256_load_si256((const __m256i *) (p + k + 96))); }
    sink ^= _mm256_extract_epi64(s, 0); *my = want;
    if (atomic_fetch_add_explicit(&bar, 1, memory_order_acq_rel) % NT == NT - 1) { _mm_sfence(); H0[0] = want; }
}
static void fast_thread(void) {  // Windows 11 は、窓のないプログラムのスレッドを遅いコアに集めるので、それをやめさせる (ggml と同じ)
    struct { ULONG v, c, s; } t = { 1, 1, 0 }; BOOL (WINAPI *f)(HANDLE, int, LPVOID, DWORD) = (void *) GetProcAddress(GetModuleHandleA("kernel32.dll"), "SetThreadInformation"); if (f) f(GetCurrentThread(), 3, &t, sizeof t); SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
}
static DWORD WINAPI worker(LPVOID a) { const int i = (int) (intptr_t) a; int seen = 0; fast_thread();
    for (;;) { int v; uint32_t my = 0; int on = 0; while ((v = atomic_load_explicit(&go_, memory_order_acquire)) == seen) { if (atomic_load_explicit(&auto_, memory_order_relaxed)) { if (!on) { on = 1; my = atomic_load(&nseq); } autorun(i, &my); } else { on = 0; _mm_pause(); } } seen = v; if (v < 0) return 0; part(i); atomic_fetch_sub_explicit(&left_, 1, memory_order_release); } }
static void work(void) { if (!share) return; atomic_store(&left_, NT - 1); atomic_fetch_add_explicit(&go_, 1, memory_order_release); part(0); while (atomic_load_explicit(&left_, memory_order_acquire)) _mm_pause(); atomic_fetch_add(&at_, share*NT); }
int main(int c, char ** v) {
    SetConsoleOutputCP(65001); N = LoadLibraryA("nvcuda.dll"); if (!N) return 1;
    F cuInit = g("cuInit"), cuDeviceGet = g("cuDeviceGet"), cuCtxCreate = g("cuCtxCreate_v2"), load = g("cuModuleLoadData"), fn = g("cuModuleGetFunction"), alloc = g("cuMemAlloc_v2"), host = g("cuMemHostAlloc"), hdp = g("cuMemHostGetDevicePointer_v2"), mkst = g("cuStreamCreate"), query = g("cuStreamQuery"), sync = g("cuStreamSynchronize"), set = g("cuMemsetD8_v2"); 
    int (__stdcall *launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **) = g("cuLaunchKernel");
    int dev; void * ctx, * mod, * st; CK(cuInit(0)); CK(cuDeviceGet(&dev, 0)); CK(cuCtxCreate(&ctx, 0, dev)); CK(mkst(&st, 0));
    FILE * f = fopen(v[1], "rb"); fseek(f, 0, SEEK_END); long z = ftell(f); rewind(f); char * img = calloc(1, z + 1); fread(img, 1, z, f); CK(load(&mod, img)); void * kb, * kt, * kp, * km, * ka, * kw; CK(fn(&kw, mod, "waitadd")); CK(fn(&kb, mod, "busy")); CK(fn(&kt, mod, "tiny")); CK(fn(&kp, mod, "tap")); CK(fn(&km, mod, "mark")); CK(fn(&ka, mod, "addh"));
    const int E = 6656, L = 52; dp w, x; const size_t vb = (size_t) 2 << 30; CK(alloc(&w, vb)); CK(alloc(&x, (size_t) E*4)); CK(set(w, 1, vb)); CK(set(x, 0, (size_t) E*4));
    float * hy, * ho; volatile uint32_t * fl; dp dy, dout, dfl; CK(host(&hy, (size_t) 65536, 2)); CK(host(&ho, (size_t) 65536, 2)); CK(host(&fl, (size_t) 4096, 2)); CK(hdp(&dy, hy, 0)); CK(hdp(&dout, ho, 0)); CK(hdp(&dfl, (void *) fl, 0)); memset(ho, 0, 65536); fl[0] = fl[16] = 0;
    wsize = (size_t) 1 << 30; W = _aligned_malloc(wsize, 4096); memset((void *) W, 3, wsize); if (c > 2) NT = atoi(v[2]); fast_thread(); SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    { struct { ULONG v, c, s; } t = { 1, 1, 0 }; BOOL (WINAPI *pf)(HANDLE, int, LPVOID, DWORD) = (void *) GetProcAddress(GetModuleHandleA("kernel32.dll"), "SetProcessInformation"); if (pf) pf(GetCurrentProcess(), 4, &t, sizeof t); } for (int i = 1; i < NT; i++) CreateThread(NULL, 0, worker, (LPVOID) (intptr_t) i, 0, NULL);
    uint32_t seq = 0; size_t off = 0;
#define BUSY(mb) do { int n_ = (int) ((mb)*1e6/16/(256*512))/4*4; if (n_ > 0) { size_t by_ = (size_t) n_*16*256*512; if (off + by_ > vb) off = 0; dp p_ = w + off; off += by_; void * a_[] = { &p_, &n_, &x }; CK(launch(kb, 512, 1, 1, 256, 1, 1, 0, st, a_, 0)); } } while (0)
#define TINY(k) for (int q_ = 0; q_ < (k); q_++) { int n_ = E; void * a_[] = { &x, &n_ }; CK(launch(kt, 26, 1, 1, 256, 1, 1, 0, st, a_, 0)); }
    const double att = 20, ffn = 84; printf("1語 = %d層 × (小さな計算 22回 + 注意 %.0fMB + FFN %.0fMB)、CPU は %dスレッド\n", L, att, ffn, NT);
    const double cm[] = { 0, 0, 4, 8, 12, 16, 20 };  // CPU が1層で読む MB。はじめの 0 は、受け渡しもしない
    for (int mode = 0; mode < 7; mode++) {
        share = (size_t) (cm[mode]*1e6/NT)/128*128; double tt = 0, tw = 0, tc = 0; const int T = 40; int nl = 0;
        for (int t = 0; t < T + 5; t++) {
            CK(sync(st)); const double t0 = now(); double w0 = 0, c0 = 0, s0 = 0; int l0 = 0;
            for (int l = 0; l < L; l++) {
                TINY(12); BUSY(att); TINY(4);
                if (mode) { seq++; int n = E; void * a[] = { &x, &dy, &dfl, &seq, &n }; CK(launch(kp, 1, 1, 1, 832, 1, 1, 0, st, a, 0)); }
                BUSY(ffn);
                if (mode) {
                    { dp q = dfl + 64; void * a[] = { &q, &seq }; CK(launch(km, 1, 1, 1, 1, 1, 1, 0, st, a, 0)); }  // FFN が終わった印 (測るため)
                    query(st); const double a0 = now(); while (fl[0] != seq) { _mm_pause(); if (now() - a0 > 3e6) { printf("印が来ません\n"); return 3; } } const double a1 = now(); work(); const double a2 = now(); w0 += a1 - a0; c0 += a2 - a1; if (fl[16] == seq) l0++; else { s0 += 1; }
                    int n = E; void * a[] = { &x, &dout, &n }; CK(launch(ka, 26, 1, 1, 256, 1, 1, 0, st, a, 0));
                }
                TINY(6);
            }
            CK(sync(st)); if (t >= 5) { tt += now() - t0; tw += w0; tc += c0; nl += l0; }
        }
        printf("CPU %4.0fMB/層%s: 1語 %6.2f ms   入力が来るのを待つ %5.2f  CPU の計算 %5.2f (%.0fGB/秒)  GPU が先に終わった層 %.1f/%d\n", cm[mode], mode ? "" : " (受け渡しなし)", tt/T/1e3, tw/T/1e3, tc/T/1e3, tc > 0 ? cm[mode]*L*T*1e6/tc/1e3 : 0., (double) nl/T, L); fflush(stdout);
    }
    // ---- GPU の中で CPU の答えを待つ形。命令を出す係 (このスレッド) は止まらずに先へ進み、計算の係 (NT 人) が GPU の印を見て動く
    G0 = fl; H0 = fl + 32; H0[0] = seq; dp dg = dfl + 128; NT = NT - 1; printf("GPU の中で待つ形 (計算の係 %d人)\n", NT);
    for (int mode = 2; mode < 9; mode++) {
        const double mb = mode < 7 ? cm[mode] : mode == 7 ? 1 : 24; share = (size_t) (mb*1e6/NT)/128*128; atomic_store(&bar, 0); atomic_store(&nseq, seq); atomic_store(&auto_, 1); double tt = 0, tl = 0; const int T = 40;
        for (int t = 0; t < T + 5; t++) {
            CK(sync(st)); const double t0 = now();
            for (int l = 0; l < L; l++) {
                TINY(12); BUSY(att); TINY(4); seq++; int n = E; { void * a[] = { &x, &dy, &dfl, &seq, &n }; CK(launch(kp, 1, 1, 1, 832, 1, 1, 0, st, a, 0)); }
                BUSY(ffn); { void * a[] = { &x, &dout, &dg, &seq, &n }; CK(launch(kw, 1, 1, 1, 832, 1, 1, 0, st, a, 0)); } if (l == 0) query(st); TINY(6);
            }
            const double t1 = now(); CK(sync(st)); if (t >= 5) { tt += now() - t0; tl += t1 - t0; }
        }
        atomic_store(&auto_, 0); Sleep(5); printf("CPU %4.0fMB/層: 1語 %6.2f ms  (命令を出し終わるまで %5.2f)\n", mb, tt/T/1e3, tl/T/1e3); fflush(stdout);
    }
    return 0;
}
