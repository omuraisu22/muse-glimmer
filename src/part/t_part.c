// 計算が合っているかの確かめ (作業場用)。いくつかのスレッドで pt_idle を回して、そのまま計算した答えとくらべる
#include "part.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
static volatile int stop; static void * th(void * a) { while (!stop) pt_idle((int) (size_t) a); return 0; }
static uint32_t rs = 1; static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static int nib(const uint8_t * r, int i) { const int b = i/128, k = i % 128; return r[b*64 + (k >= 64)*32 + (k & 31)] >> (k & 32 ? 4 : 0) & 15; }
int main(void) {
    const int n = 256, l = 11; static float sg[256], su[256], sd[256], bu[256], bd[256], od[PT_E]; uint8_t * w = aligned_alloc(64, (size_t) 3*n*PT_RB); for (size_t i = 0; i < (size_t) 3*n*PT_RB; i++) w[i] = (uint8_t) (rnd() >> 7);
    for (int i = 0; i < n; i++) { sg[i] = .002f*(1 + (rnd() & 7)); su[i] = .003f; sd[i] = .1f + .01f*(rnd() & 7); bu[i] = bd[i] = 1; } for (int i = 0; i < PT_E; i++) od[i] = .5f + .1f*(rnd() & 3);
    PM.n = 1; PM.nc[l] = n; PM.g[l] = w; PM.u[l] = w + n*PT_RB; PM.d[l] = w + 2*n*PT_RB; PM.sg[l] = sg; PM.su[l] = su; PM.sd[l] = sd; PM.bu[l] = bu; PM.bd[l] = bd; PM.od[l] = od; PM.dy[l] = .05f; PM.cut[l] = 0;
    const size_t RG = pt_layout(PT_NT).size; uint8_t * h = pt_grab(RG*PT_RG); pt_bell * be = pt_grab(4096); pt_start(h, be); pthread_t T[4]; for (size_t i = 0; i < 4; i++) pthread_create(T + i, 0, th, (void *) i);
    uint32_t seq = 0; double worst = 0;
    for (int rep = 0; rep < 60; rep++) {
        const int nt = rep < 20 ? 1 : 1 + rnd() % PT_NT; const pt_lay L = pt_layout(nt); uint8_t * H = h + (l % PT_RG)*RG; int8_t * y = (int8_t *) (H + L.y); for (int i = 0; i < nt*PT_E; i++) y[i] = (int8_t) ((int) (rnd() % 255) - 127) / (1 + rep % 3);
        const uint32_t m = ++seq; for (int i = 0; i < nt*26; i++) ((volatile uint32_t *) (H + L.tag))[i] = m; be[m % PT_BELL].job = l | nt << 8; __sync_synchronize(); be[m % PT_BELL].seq = m; while (*(volatile uint32_t *) (H + L.done) != m);
        const float * o = (const float *) (H + L.out); double e = 0, s = 0;
        for (int t = 0; t < nt; t += 1 + nt/3) { static double r[PT_E]; memset(r, 0, sizeof r); const int8_t * v = y + (size_t) t*PT_E;
            for (int j = 0; j < n; j++) { long long a = 0, b = 0; for (int i = 0; i < PT_E; i++) { a += (nib(PM.g[l] + j*PT_RB, i) - 8)*v[i]; b += (nib(PM.u[l] + j*PT_RB, i) - 8)*v[i]; } const double g = sg[j]*.05*a, u = su[j]*.05*b, k = g/(1 + exp(-g))*u*sd[j]; for (int i = 0; i < PT_E; i++) r[i] += k*(nib(PM.d[l] + j*PT_RB, i) - 8); }
            for (int i = 0; i < PT_E; i++) { const double d = o[(size_t) t*PT_E + i] - r[i]*od[i]; e += d*d; s += r[i]*od[i]*r[i]*od[i]; } }
        if (sqrt(e/s) > worst) worst = sqrt(e/s);
    }
    stop = 1; printf("一番大きいずれ %.5f\n", worst); return worst < .01 ? 0 : 1;
}
