// 作業場での確かめ: 何本かのスレッドで、列に入れた仕事を片づける
#include "fine.h"
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#include <immintrin.h>
static atomic_int stop_;
static void * th(void * a) { const int i = (int) (long) a; while (!atomic_load_explicit(&stop_, memory_order_relaxed)) { fn_idle(i); _mm_pause(); } return 0; }
double fn_bench(int layer, int nt, const int8_t * y, fn_tab * tab, const fn_ent * list, float * out, int nth, int rep) {
    static _Alignas(64) volatile uint32_t dn[16], yt[26 * 64]; pthread_t t[FN_TH]; atomic_store(&stop_, 0); for (int i = 0; i < nth; i++) pthread_create(t + i, 0, th, (void *) (long) i); struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
    for (int r = 0; r < rep; r++) { const fn_job q = { layer, nt, y, yt, tab, list, out, dn }; const uint32_t n = fn_next(); fn_push(&q); for (int i = 0; i < 26 * nt; i++) yt[i] = n; for (int i = FN_NB - 1; i >= 0; i--) tab[i].seq = n; while (dn[0] != n) _mm_pause(); }
    clock_gettime(CLOCK_MONOTONIC, &b); atomic_store(&stop_, 1); for (int i = 0; i < nth; i++) pthread_join(t[i], 0); return ((b.tv_sec - a.tv_sec)*1e3 + (b.tv_nsec - a.tv_nsec)/1e6)/rep;
}
