// 3bit の符号さがし: 1行3ビット。段の番号6ビット = 上3ビット (自分のビット ^ 前のビットの XOR)、下3ビット (前のビットの XOR だけ)。段は64個 (平均で決め直す)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <thread>
#include <cstring>
#include <mutex>
static int par(unsigned v) { return __builtin_parity(v); }
struct Code { unsigned m[6]; };  // 前の NB ビット (状態) へのマスク
static double run(const Code & c, int NB, std::vector<float> & L, int cols, int seed, std::vector<double> * G, bool add) {
    const int NS = 1 << NB; std::vector<uint8_t> f(NS); for (int s = 0; s < NS; s++) { int v = 0; for (int i = 0; i < 6; i++) v |= par(s & c.m[i]) << i; f[s] = v; }
    std::mt19937 g(seed); std::normal_distribution<float> nd; std::vector<float> A(NS), B(NS); std::vector<uint8_t> bp((size_t) 256*NS); float x[256]; double E = 0;
    for (int q = 0; q < cols; q++) {
        std::fill(A.begin(), A.end(), 1e30f); A[0] = 0;
        for (int k = 0; k < 256; k++) { x[k] = nd(g); uint8_t * b = &bp[(size_t) k*NS]; float d[64]; for (int i = 0; i < 64; i++) d[i] = (x[k] - L[i])*(x[k] - L[i]);
            for (int n = 0; n < NS; n++) { const int u = n & 7, lo = n >> 3; float m = 3e38f; int h = 0; for (int t = 0; t < 8; t++) { const int p = t << (NB - 3) | lo; const float v = A[p] + d[f[p] ^ u << 3]; if (v < m) { m = v; h = t; } } B[n] = m; b[n] = h; }
            A.swap(B); }
        int n = 0; for (int i = 1; i < NS; i++) if (A[i] < A[n]) n = i; E += A[n];
        if (G) for (int k = 255; k >= 0; k--) { const int p = bp[(size_t) k*NS + n] << (NB - 3) | n >> 3, i = f[p] ^ (n & 7) << 3; (*G)[2*i]++; (*G)[2*i + 1] += x[k]; n = p; }
    }
    return E/(cols*256.0);
}
static void upd(std::vector<float> & L, std::vector<double> & G, bool add) {
    for (int i = 32; i < 64; i++) { const double n = G[2*i] + G[2*(63 - i)], t = G[2*i + 1] - G[2*(63 - i) + 1]; if (n > 0) { L[i] = t/n; L[63 - i] = -L[i]; } }
    if (add) {  // 段 = 上3ビットの表 + 下3ビットの表 に、数の重さつきで一番近いもの
        double T[8] = {}, U[8] = {}; for (int z = 0; z < 50; z++) { for (int a = 0; a < 8; a++) { double s = 0, n = 0; for (int b = 0; b < 8; b++) { const double w = G[2*(a*8 + b)] + G[2*(63 - a*8 - b)] + 1e-3; s += w*(L[a*8 + b] - U[b]); n += w; } T[a] = s/n; } for (int b = 0; b < 8; b++) { double s = 0, n = 0; for (int a = 0; a < 8; a++) { const double w = G[2*(a*8 + b)] + G[2*(63 - a*8 - b)] + 1e-3; s += w*(L[a*8 + b] - T[a]); n += w; } U[b] = s/n; } }
        for (int i = 0; i < 64; i++) L[i] = T[i >> 3] + U[i & 7];
    }
}
int main(int ac, char ** av) {
    const int NB = atoi(av[1]), tries = atoi(av[2]), cols = atoi(av[3]); const bool add = ac > 4 && atoi(av[4]); std::mutex mu; double best = 1; std::vector<std::thread> th; std::vector<std::pair<double, Code>> R;
    for (int q = 0; q < 2; q++) th.emplace_back([&, q] { std::mt19937 g(7 + q + NB*100);
        for (int t = 0; t < tries; t++) { Code c; for (int i = 0; i < 6; i++) do c.m[i] = g() & ((1u << NB) - 1); while (!c.m[i]);
            std::vector<float> L(64); for (int i = 0; i < 64; i++) { double lo = -6, hi = 6, p = (i + .5)/64; for (int z = 0; z < 60; z++) { const double m = (lo + hi)/2; (0.5*erfc(-m/sqrt(2.)) < p ? lo : hi) = m; } L[i] = lo*0.99; }
            double e = 1; for (int it = 0; it < 7; it++) { std::vector<double> G(128, 0); e = run(c, NB, L, cols, 1 + it, &G, add); if (it == 2 && e > best*1.12) break; upd(L, G, add); }
            e = run(c, NB, L, cols*2, 99, 0, add); std::lock_guard<std::mutex> l(mu); R.push_back({e, c}); if (e < best) { best = e; printf("%d通り 誤差 %.4f  %x %x %x %x %x %x  段 %.3f %.3f %.3f %.3f … %.3f %.3f\n", 1 << NB, e, c.m[0], c.m[1], c.m[2], c.m[3], c.m[4], c.m[5], L[32], L[33], L[34], L[40], L[56], L[63]); fflush(stdout); } } });
    for (auto & t : th) t.join(); return 0;
}
