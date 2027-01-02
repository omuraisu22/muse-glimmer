// 「分け合い」の CPU の計算だけの速さを測る (PC 用)。中身はでたらめな数。muse-partbench.exe くり返し
// 測っていないときは、どのスレッドも眠る。優先度は上げない。何があっても 1分半で終わる
#include "part.h"
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>
#define NL 12
static volatile LONG on_; static HANDLE ev[PT_TH];
static double now(void) { static LARGE_INTEGER f; LARGE_INTEGER t; if (!f.QuadPart) QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t); return 1e6*(double) t.QuadPart/(double) f.QuadPart; }
static DWORD WINAPI th(LPVOID a) { const int i = (int) (intptr_t) a; for (;;) { WaitForSingleObject(ev[i], INFINITE); while (on_) { pt_idle(i); _mm_pause(); } } return 0; }
static DWORD WINAPI dog(LPVOID a) { (void) a; Sleep(90000); printf(" 時間がたったので、やめます\n"); fflush(stdout); TerminateProcess(GetCurrentProcess(), 3); return 0; }
static uint32_t rs = 1; static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static int cmp(const void * a, const void * b) { const double x = *(const double *) a, y = *(const double *) b; return x < y ? -1 : x > y; }
int main(int c, char ** v) {
    { HANDLE d = CreateThread(0, 0, dog, 0, 0, 0); SetThreadPriority(d, THREAD_PRIORITY_TIME_CRITICAL); }
    const int rep = c > 1 ? atoi(v[1]) : 600, M = 2560; const size_t RG = pt_layout(PT_NT).size; uint8_t * ho = VirtualAlloc(0, RG*PT_RG, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); pt_bell * be = VirtualAlloc(0, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    static float one[PT_F], od[PT_E], bu[4][PT_F]; for (int i = 0; i < PT_F; i++) one[i] = 1e-3f; for (int i = 0; i < PT_E; i++) od[i] = 1; for (int k = 0; k < 4; k++) for (int i = 0; i < PT_F; i++) bu[k][i] = (rnd() & 1023) < (uint32_t) (k*256) ? 0.0f : 1e30f;
    for (int l = 0; l < NL; l++) { const size_t n = (size_t) M*PT_RB; uint8_t * w = pt_grab(3*n); if (!w) return 1; for (size_t i = 0; i < 3*n; i += 4) *(uint32_t *) (w + i) = rnd(); PM.g[l] = w; PM.u[l] = w + n; PM.d[l] = w + 2*n; PM.sg[l] = PM.su[l] = PM.sd[l] = one; PM.bd[l] = bu[0]; PM.od[l] = od; PM.dy[l] = 1; PM.cut[l] = 1e-20f; } PM.n = NL; pt_start(ho, be);
    SYSTEM_INFO si; GetSystemInfo(&si); printf("論理コア %d\n", (int) si.dwNumberOfProcessors); fflush(stdout); HANDLE H[PT_TH]; for (int i = 0; i < 20; i++) { ev[i] = CreateEventA(0, FALSE, FALSE, 0); H[i] = CreateThread(0, 0, th, (LPVOID) (intptr_t) i, 0, 0); }
    BOOL (WINAPI * sti)(HANDLE, int, void *, DWORD) = (void *) GetProcAddress(GetModuleHandleA("kernel32.dll"), "SetThreadInformation"); for (int i = 0; i < 20; i++) { struct { ULONG v, c, s; } q = { 1, 1, 0 }; if (sti) sti(H[i], 3, &q, sizeof q); } uint32_t seq = 0; static double tm[4000];
    static const int T[] = { 13, 16, 10 }, N[] = { 1536, 2048, 2560 };
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) for (int k = 0; k < (a ? 1 : 3); k++) {
        for (int l = 0; l < NL; l++) { PM.nc[l] = N[b]; PM.bu[l] = bu[k]; } on_ = 1; for (int i = 0; i < T[a]; i++) SetEvent(ev[i]); Sleep(10); double s = 0;
        for (int r = 0; r < rep && r < 4000; r++) {
            const int l = r % NL; const pt_lay L = pt_layout(1); uint8_t * h = ho + (l % PT_RG)*RG; const uint32_t n = ++seq; int8_t * y = (int8_t *) (h + L.y); for (int i = 0; i < PT_E; i += 4) *(uint32_t *) (y + i) = rnd() & 0x1f1f1f1f;
            double w = now(); while (now() - w < 250) _mm_pause();  // GPU が注意を計算しているあいだ
            _mm_mfence(); w = now(); for (int i = 0; i < 26; i++) ((volatile uint32_t *) (h + L.tag))[i] = n; be[n % PT_BELL].job = (uint32_t) l | 1u << 8; _mm_sfence(); be[n % PT_BELL].seq = n;
            while (*(volatile uint32_t *) (h + L.done) != n) { _mm_pause(); if (now() - w > 2e6) { printf(" 時間切れ\n"); return 2; } } s += tm[r] = now() - w;
        }
        on_ = 0; qsort(tm, rep, sizeof *tm, cmp); printf("%2d本 部品 %d個 (%2d%% は gate だけ): 平均 %.0f us、中央 %.0f、9割 %.0f、99%% %.0f  (%.1f GB/秒)\n", T[a], N[b], k*25, s/rep, tm[rep/2], tm[rep*9/10], tm[rep*99/100], N[b]*(double) PT_RB*(3 - .5*k)/(s/rep)/1e3); fflush(stdout); Sleep(50);
    }
    return 0;
}
