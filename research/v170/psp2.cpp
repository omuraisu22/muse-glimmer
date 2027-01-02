// psp.cpp に、さかのぼりと、段の決め直し (2枚の段の和が x に一番近くなるように) を足したもの
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <thread>
#include <cstring>
static int par(int v) { return __builtin_parity(v); }
static int levE(int h, int n) { const int w = (h << 7 | n >> 1) << 1 | (n & 1); return par(w & 0xe6) | par(w & 0x54) << 1 | (par(w & 0x13c) ^ (w & 1)) << 2; }
static int levO(int h, int n) { const int w = (h << 6 | n >> 2) << 2 | (n & 3); return par(w & 0x90) | (par(w & 0x264) ^ (w & 1)) << 1 | (par(w & 0x360) ^ (w >> 1 & 1)) << 2; }
static uint8_t I[2][256][4];
struct S { float c; uint8_t s, h, i, v; };
int main(int ac, char ** av) {
    const int K = atoi(av[1]), cols = atoi(av[2]), iters = atoi(av[3]); const float r2 = atof(av[4]); const int nt = 2;
    const float a[4] = {17*1.6805f/126, 37*1.6805f/126, 65*1.6805f/126, 1.6805f}, b[4] = {8*1.6976f/127, 40*1.6976f/127, 67*1.6976f/127, 1.6976f}; float L[2][2][8];  // [枚][偶奇][番号]
    for (int i = 0; i < 4; i++) { L[0][0][3 - i] = -a[i]; L[0][0][4 + i] = a[i]; L[0][1][3 - i] = -b[i]; L[0][1][4 + i] = b[i]; }
    for (int o = 0; o < 2; o++) for (int i = 0; i < 8; i++) L[1][o][i] = r2*L[0][o][i];
    for (int s = 0; s < 256; s++) for (int u = 0; u < 4; u++) { if (u < 2) I[0][s][u] = levE(s >> 7, (s << 1 | u) & 255); I[1][s][u] = levO(s >> 6, (s << 2 | u) & 255); }
    for (int it = 0; it < iters; it++) {
        std::vector<double> err(nt); std::vector<std::thread> th; std::vector<std::vector<double>> G(nt, std::vector<double>(2*64*2, 0));  // [偶奇][i1*8+i2] の数と合計
        for (int q = 0; q < nt; q++) th.emplace_back([&, q] {
            std::mt19937 g(100 + q + 10*it); std::normal_distribution<float> nd; double E = 0; std::vector<S> T(257*256*K); float x[256];
            for (int c = 0; c < cols; c++) {
                S * A = &T[0]; for (int i = 0; i < 256*K; i++) A[i] = {1e30f, 0, 0, 0, 0}; A[0].c = 0;
                for (int k = 0; k < 256; k++) {
                    x[k] = nd(g); const int o = k & 1, lb = o ? 2 : 1, nb = 1 << lb; A = &T[(size_t) k*256*K]; S * B = &T[(size_t) (k + 1)*256*K];
                    for (int n = 0; n < 256; n++) { S * w = B + n*K; for (int i = 0; i < K; i++) w[i] = {3e38f, 0, 0, 0, 0}; const int u = n & (nb - 1);
                        for (int h = 0; h < nb; h++) { const int p = h << (8 - lb) | n >> lb; const float y = x[k] - L[0][o][I[o][p][u]];
                            for (int i = 0; i < K; i++) { const S & e = A[p*K + i]; if (e.c >= 1e30f) continue;
                                for (int v = 0; v < nb; v++) { const float d = y - L[1][o][I[o][e.s][v]], f = e.c + d*d; const uint8_t t = (e.s << lb | v) & 255; const S z_ = {f, t, (uint8_t) h, (uint8_t) i, (uint8_t) v};
                                    int j = -1; for (int z = 0; z < K; z++) if (w[z].c < 3e38f && w[z].s == t) j = z;
                                    if (j >= 0) { if (f < w[j].c) { w[j] = z_; while (j > 0 && w[j].c < w[j - 1].c) { std::swap(w[j], w[j - 1]); j--; } } continue; }
                                    if (f < w[K - 1].c) { w[K - 1] = z_; j = K - 1; while (j > 0 && w[j].c < w[j - 1].c) { std::swap(w[j], w[j - 1]); j--; } } } } } }
                }
                S * B = &T[(size_t) 256*256*K]; int m = 0; for (int i = 1; i < 256*K; i++) if (B[i].c < B[m].c) m = i; E += B[m].c;
                for (int k = 255; k >= 0; k--) { const S e = T[(size_t) (k + 1)*256*K + m]; const int o = k & 1, lb = o ? 2 : 1, n = m/K, p = e.h << (8 - lb) | n >> lb, pm = p*K + e.i; const S & pe = T[(size_t) k*256*K + pm];
                    const int i1 = I[o][p][n & ((1 << lb) - 1)], i2 = I[o][pe.s][e.v]; G[q][(o*64 + i1*8 + i2)*2]++; G[q][(o*64 + i1*8 + i2)*2 + 1] += x[k]; m = pm; }
            }
            err[q] = E;
        });
        for (auto & t : th) t.join();
        double E = 0; for (double e : err) E += e;
        for (int q = 1; q < nt; q++) for (size_t i = 0; i < G[0].size(); i++) G[0][i] += G[q][i];
        for (int z = 0; z < 200; z++) for (int s = 0; s < 2; s++) for (int o = 0; o < 2; o++) for (int i = 4; i < 8; i++) { double num = 0, den = 0;  // 符号で対称に
            for (int j = 0; j < 8; j++) for (int f = 0; f < 2; f++) { const int ii = f ? 7 - i : i, idx = (o*64 + (s ? j*8 + ii : ii*8 + j))*2; const double n = G[0][idx], t = G[0][idx + 1], r = t - n*L[1 - s][o][j]; num += f ? -r : r; den += n; }
            const float v = num/(den + 1e-9); L[s][o][i] = v; L[s][o][7 - i] = -v; }
        printf("%d回目 誤差 %.4f  1枚目 %.3f %.3f %.3f %.3f | %.3f %.3f %.3f %.3f  2枚目 %.3f %.3f %.3f %.3f | %.3f %.3f %.3f %.3f\n", it, E/(nt*cols*256.0), L[0][0][4], L[0][0][5], L[0][0][6], L[0][0][7], L[0][1][4], L[0][1][5], L[0][1][6], L[0][1][7], L[1][0][4], L[1][0][5], L[1][0][6], L[1][0][7], L[1][1][4], L[1][1][5], L[1][1][6], L[1][1][7]); fflush(stdout);
    }
    return 0;
}
