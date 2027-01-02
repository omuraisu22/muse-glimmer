// 作業場での確かめ: 何本かのスレッドで、GPU の代わりに知らせを書いて、仕事を片づけさせる
#include "fine.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>
static atomic_int stop_; static uint32_t seq_; static uint8_t * ho; static fn_bell * be;
static void * th(void * a) { const int i = (int) (long) a; while (!atomic_load_explicit(&stop_, memory_order_relaxed)) { fn_idle(i); _mm_pause(); } return 0; }
double fn_bench(int layer, int nt, const int8_t * y, const fn_tab * tab, const fn_ent * list, int nl, float * out, int nth, int rep, int lead, int stop_us) {  // lead: 知らせから、選んだ部品が決まるまでの時間 (マイクロ秒)、stop_us: そこから、時間切れまでの時間 (-1 なら、なし)
    if (!ho) { ho = aligned_alloc(4096, fn_layout(FN_NT).size * FN_RG); memset(ho, 0, fn_layout(FN_NT).size * FN_RG); be = aligned_alloc(4096, 4096); memset(be, 0, 4096); fn_start(ho, be); }
    pthread_t t[FN_TH]; atomic_store(&stop_, 0); for (int i = 0; i < nth; i++) pthread_create(t + i, 0, th, (void *) (long) i); struct timespec a, b; const fn_lay L = fn_layout(nt); uint8_t * H = ho + (layer % FN_RG) * fn_layout(FN_NT).size; double s = 0;
    for (int r = 0; r < rep; r++) {
        const uint32_t n = ++seq_; memcpy(H + L.y, y, (size_t) nt * FN_E); memcpy(H + L.list, list, (size_t) nl * 8); fn_tab * T = (fn_tab *) (H + L.tab); for (int i = 0; i < FM.nb[layer]; i++) { T[i].at = tab[i].at; T[i].n = tab[i].n; T[i].nb = (uint32_t) FM.nb[layer]; } if (stop_us >= 0) ((volatile uint32_t *) ((uint8_t *) be + FN_HS))[4] = n - 1;
        clock_gettime(CLOCK_MONOTONIC, &a); atomic_thread_fence(memory_order_seq_cst); for (int i = 0; i < nt * 26; i++) ((volatile uint32_t *) (H + L.tag))[i] = n; be[n % FN_BELL].job = layer | nt << 8; be[n % FN_BELL].seq = n; if (lead) { struct timespec c; do { _mm_pause(); clock_gettime(CLOCK_MONOTONIC, &c); } while ((c.tv_sec - a.tv_sec)*1e6 + (c.tv_nsec - a.tv_nsec)/1e3 < lead); a = c; } atomic_thread_fence(memory_order_seq_cst); for (int i = FM.nb[layer] - 1; i >= 0; i--) T[i].seq = n;
        if (stop_us >= 0) { struct timespec c; do { _mm_pause(); clock_gettime(CLOCK_MONOTONIC, &c); } while ((c.tv_sec - a.tv_sec)*1e6 + (c.tv_nsec - a.tv_nsec)/1e3 < stop_us); ((volatile uint32_t *) ((uint8_t *) be + FN_HS))[4] = n; }  // 「もうすぐ足す」
        while (*(volatile uint32_t *) (H + L.done) != n) _mm_pause(); clock_gettime(CLOCK_MONOTONIC, &b); s += (b.tv_sec - a.tv_sec)*1e3 + (b.tv_nsec - a.tv_nsec)/1e6;
    }
    memcpy(out, H + L.out, (size_t) nt * FN_E * 4); atomic_store(&stop_, 1); for (int i = 0; i < nth; i++) pthread_join(t[i], 0); return s/rep;
}
