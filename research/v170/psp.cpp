// 1枚目の状態 256通りごとに、良いものを K 個ずつ残す選び方 (GPU で、スレッド1本が1つの状態を受け持てる)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <thread>
static int par(int v) { return __builtin_parity(v); }
static int levE(int h, int n) { const int w = (h << 7 | n >> 1) << 1 | (n & 1); return par(w & 0xe6) | par(w & 0x54) << 1 | (par(w & 0x13c) ^ (w & 1)) << 2; }
static int levO(int h, int n) { const int w = (h << 6 | n >> 2) << 2 | (n & 3); return par(w & 0x90) | (par(w & 0x264) ^ (w & 1)) << 1 | (par(w & 0x360) ^ (w >> 1 & 1)) << 2; }
static float V[2][256][4];
struct S { float c; uint8_t s; };
int main(int ac, char ** av) {
    const int K = atoi(av[1]), cols = atoi(av[2]); const float r2 = atof(av[3]), s1 = ac > 4 ? atof(av[4]) : 1.0f; const int nt = 2;
    const float a[4] = {17*1.6805f/126, 37*1.6805f/126, 65*1.6805f/126, 1.6805f}, b[4] = {8*1.6976f/127, 40*1.6976f/127, 67*1.6976f/127, 1.6976f}; float L[2][8];
    for (int i = 0; i < 4; i++) { L[0][3 - i] = -a[i]; L[0][4 + i] = a[i]; L[1][3 - i] = -b[i]; L[1][4 + i] = b[i]; }
    for (int s = 0; s < 256; s++) for (int u = 0; u < 4; u++) { if (u < 2) V[0][s][u] = L[0][levE(s >> 7, (s << 1 | u) & 255)]; V[1][s][u] = L[1][levO(s >> 6, (s << 2 | u) & 255)]; }
    std::vector<double> err(nt); std::vector<std::thread> th;
    for (int q = 0; q < nt; q++) th.emplace_back([&, q] {
        std::mt19937 g(100 + q); std::normal_distribution<float> nd; double E = 0; std::vector<S> A(256*K), B(256*K);
        for (int c = 0; c < cols; c++) {
            for (auto & e : A) e = {1e30f, 0}; A[0] = {0.f, 0};
            for (int k = 0; k < 256; k++) {
                const float x = nd(g); const int o = k & 1, lb = o ? 2 : 1, nb = 1 << lb;
                for (int n = 0; n < 256; n++) { S * w = &B[n*K]; for (int i = 0; i < K; i++) w[i] = {3e38f, 0}; const int u = n & (nb - 1);
                    for (int h = 0; h < nb; h++) { const int p = h << (8 - lb) | n >> lb; const float y = x - s1*V[o][p][u];
                        for (int i = 0; i < K; i++) { const S & e = A[p*K + i]; if (e.c >= 1e30f) continue;
                            for (int v = 0; v < nb; v++) { const float d = y - s1*r2*V[o][e.s][v], f = e.c + d*d; const uint8_t t = (e.s << lb | v) & 255;
                                // 同じ状態がもうあれば、良いほうだけ残す
                                int j = -1; for (int z = 0; z < K; z++) if (w[z].c < 3e38f && w[z].s == t) j = z;
                                if (j >= 0) { if (f < w[j].c) { w[j].c = f; while (j > 0 && w[j].c < w[j - 1].c) { std::swap(w[j], w[j - 1]); j--; } } continue; }
                                if (f < w[K - 1].c) { w[K - 1] = {f, t}; j = K - 1; while (j > 0 && w[j].c < w[j - 1].c) { std::swap(w[j], w[j - 1]); j--; } } } } } }
                A.swap(B);
            }
            float m = 1e30f; for (auto & e : A) m = std::min(m, e.c); E += m;
        }
        err[q] = E;
    });
    for (auto & t : th) t.join();
    double E = 0; for (double e : err) E += e; printf("K %d 比 %.3f 倍率 %.2f: 誤差 %.4f\n", K, r2, s1, E/(nt*cols*256.0)); return 0;
}
