// 「清書」の CPU の計算だけの速さを測る (PC 用)。muse-finebench.exe ファイル 部品の数 くり返し
// 測っていないときは、どのスレッドも眠る。優先度は上げない (前に、高い優先度で空回りさせて、PC を固まらせてしまった)
#include "fine.h"
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>
static volatile LONG on_, mode_; static HANDLE ev[FN_TH]; static uint8_t * ho; static fn_bell * be; static int ls[64], nl; static volatile LONG64 cur_; static volatile LONG left_; static int nth_; static size_t total_; static uint32_t * pick_; static int NR; static volatile LONG64 sink_;
static double now(void) { static LARGE_INTEGER f; LARGE_INTEGER t; if (!f.QuadPart) QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t); return 1e6*(double) t.QuadPart/(double) f.QuadPart; }
static inline uint64_t rd(const uint8_t * p, size_t n) { __m256i s = _mm256_setzero_si256(); for (size_t k = 0; k < n; k += 128) { s = _mm256_xor_si256(s, _mm256_load_si256((const __m256i *) (p + k))); s = _mm256_xor_si256(s, _mm256_load_si256((const __m256i *) (p + k + 64))); } return (uint64_t) _mm256_extract_epi64(s, 0); }
static DWORD WINAPI th(LPVOID a) {
    const int i = (int) (intptr_t) a;
    for (;;) {
        WaitForSingleObject(ev[i], INFINITE);
        if (mode_ == 0) while (on_) { fn_idle(i); _mm_pause(); }
        else {  // 読むだけ。1: 続けて読む、2: 部品の行をばらばらに、3: 2 と同じで、2つ先を先読み
            uint64_t s = 0; const int m = mode_;
            for (;;) { const LONG64 k = InterlockedExchangeAdd64(&cur_, 16); if (k >= (LONG64) total_) break; for (LONG64 j = k; j < k + 16 && j < (LONG64) total_; j++) { const uint32_t w = pick_[j]; const uint8_t * p = m == 1 ? FM.ra[ls[j/NR % nl]] + (size_t) (j % NR)*FN_RA : FM.ra[w >> 16] + (size_t) (w & 0xffff)*FN_RA; if (m == 3 && j + 2 < (LONG64) total_) { const uint32_t w2 = pick_[j + 2]; const uint8_t * q = FM.ra[w2 >> 16] + (size_t) (w2 & 0xffff)*FN_RA; for (int z = 0; z < FN_RA; z += 64) _mm_prefetch((const char *) q + z, _MM_HINT_T0); } s ^= rd(p, FN_RA - 64); } }
            sink_ ^= (LONG64) s; InterlockedDecrement(&left_);
        }
    }
    return 0;
}
static uint32_t rs = 1; static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static DWORD WINAPI dog(LPVOID a) { Sleep(120000); printf(" 2分たったので、やめます\n"); fflush(stdout); TerminateProcess(GetCurrentProcess(), 3); return 0; }  // 何があっても、2分で終わる
int main(int c, char ** v) {
    { HANDLE d = CreateThread(0, 0, dog, 0, 0, 0); SetThreadPriority(d, THREAD_PRIORITY_TIME_CRITICAL); }
    const int K = c > 2 ? atoi(v[2]) : 3300, rep = c > 3 ? atoi(v[3]) : 200; if (!fn_open(v[1])) { printf("読めません\n"); return 1; }
    const size_t RG = fn_layout(FN_NT).size; ho = VirtualAlloc(0, RG*FN_RG, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); be = VirtualAlloc(0, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); fn_start(ho, be); for (int l = 0; l < 64; l++) if (FM.nb[l]) { ls[nl++] = l; NR = FM.nb[l]*256; }
    SYSTEM_INFO si; GetSystemInfo(&si); printf("論理コア %d、層 %d、部品 %d個\n", (int) si.dwNumberOfProcessors, FM.n, K); fflush(stdout); SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    HANDLE H[FN_TH]; for (int i = 0; i < 20; i++) { ev[i] = CreateEventA(0, FALSE, FALSE, 0); H[i] = CreateThread(0, 0, th, (LPVOID) (intptr_t) i, 0, 0); }
    BOOL (WINAPI * sti)(HANDLE, int, void *, DWORD) = (void *) GetProcAddress(GetModuleHandleA("kernel32.dll"), "SetThreadInformation"); uint32_t seq = 0; const fn_lay L = fn_layout(1); pick_ = malloc(200000*4); while (total_ < 120000) for (int k = 0; k < nl; k++) for (int j = 0; j < NR; j++) if (total_ < 199999 && rnd()/4294967296.0 < FM.freq[ls[k]][j]*K/3300.0) pick_[total_++] = (uint32_t) ls[k] << 16 | (uint32_t) j;  // ほんとうの選ばれ方と同じ割合で、行の番号の順に
    static const struct { int n, eco; unsigned long long mask; const char * s; } T[] = { { 13, 0, 0, "そのまま" }, { 13, 1, 0, "電力制限なし" }, { 6, 1, 0x555, "P だけ1本ずつ" }, { 12, 1, 0xfff, "P だけ2本ずつ" }, { 14, 1, 0xff555, "P 1本ずつ＋E" }, { 20, 1, 0, "20本" }, { 10, 1, 0, "10本" }, { 8, 1, 0, "8本" } };
    for (size_t k = 0; k < sizeof T/sizeof *T; k++) {
        nth_ = T[k].n; for (int i = 0; i < 20; i++) { struct { ULONG v, c, s; } q = { 1, T[k].eco, 0 }; if (sti) sti(H[i], 3, &q, sizeof q); DWORD_PTR m = (1ull << si.dwNumberOfProcessors) - 1; if (T[k].mask) { int a = 0; for (int b = 0; b < 64; b++) if (T[k].mask >> b & 1) { if (a == i) m = 1ull << b; a++; } } SetThreadAffinityMask(H[i], m); }
        printf("%-22s %2d本:", T[k].s, T[k].n);
        for (int m = 1; m <= 3; m++) { mode_ = m; cur_ = 0; left_ = nth_; const double a = now(); for (int i = 0; i < nth_; i++) SetEvent(ev[i]); while (left_ > 0) Sleep(1); printf(" %s %.1f GB/秒", m == 1 ? "続けて読む" : m == 2 ? "選んだ行" : "先読みつき", total_*(FN_RA - 64.0)/(now() - a)/1e3); }
        mode_ = 0; on_ = 1; for (int i = 0; i < nth_; i++) SetEvent(ev[i]); Sleep(20); double s = 0, mx = 0, np_ = 0;
        for (int r = 0; r < rep; r++) {
            const int l = ls[r % nl]; uint8_t * h = ho + (l % FN_RG)*RG; const uint32_t n = ++seq; int8_t * y = (int8_t *) (h + L.y); for (int i = 0; i < FN_E; i += 4) *(uint32_t *) (y + i) = rnd() & 0x1f1f1f1f; fn_tab * t = (fn_tab *) (h + L.tab); fn_ent * e = (fn_ent *) (h + L.list);
            for (int b = 0; b < FN_NB; b++) { int m = 0; fn_ent * q = e + b*L.cap; if (b >= FM.nb[l]) break; for (int j = 0; j < 256; j++) if (rnd()/4294967296.0 < FM.freq[l][b*256 + j]*K/3300.0) { np_++; q[m].j = (uint16_t) (b*256 + j); q[m].t = 0; q[m].a = 0x3c00; q[m].u = 0x3c00; m++; } t[b].at = (uint32_t) (b*L.cap); t[b].n = (uint32_t) m | (uint32_t) m << 16; t[b].nb = (uint32_t) FM.nb[l]; }
            const double w = now(); while (now() - w < 300) _mm_pause();  // GPU が gate と up を計算しているあいだ
            _mm_mfence(); const double a = now(); for (int i = 0; i < 26; i++) ((volatile uint32_t *) (h + L.tag))[i] = n; for (int b = 0; b < FM.nb[l]; b++) t[b].seq = n; be[n % FN_BELL].job = (uint32_t) l | 1u << 8; _mm_sfence(); be[n % FN_BELL].seq = n;
            while (*(volatile uint32_t *) (h + L.done) != n) { _mm_pause(); if (now() - a > 2e6) { printf(" 時間切れ\n"); return 2; } } const double d = now() - a; s += d; if (d > mx) mx = d;
        }
        on_ = 0; printf("  清書 %.0f個 1回 %.0f us (いちばん遅い %.0f)、gate と up の行だけで %.1f GB/秒\n", np_/rep, s/rep, mx, np_*(FN_RA - 64.0)/s/1e3); fflush(stdout); Sleep(100);
    }
    return 0;
}
