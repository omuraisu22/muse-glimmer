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
struct Code { unsigned m[6], o[6]; };  // 前の NB ビット (状態) へのマスクと、自分の3ビットへのマスク
static double run(const Code & c, int NB, std::vector<float> & L, int cols, int seed, std::vector<double> * G, bool add) {
    const int NS = 1 << NB; std::vector<uint8_t> f(NS); for (int s = 0; s < NS; s++) { int v = 0; for (int i = 0; i < 6; i++) v |= par(s & c.m[i]) << i; f[s] = v; }
    std::mt19937 g(seed); std::normal_distribution<float> nd; std::vector<float> A(NS), B(NS); std::vector<uint8_t> bp((size_t) 256*NS); uint8_t w[8]; for (int u = 0; u < 8; u++) { w[u] = 0; for (int i = 0; i < 6; i++) w[u] |= par(u & c.o[i]) << i; } float x[256]; double E = 0;
    for (int q = 0; q < cols; q++) {
        std::fill(A.begin(), A.end(), 1e30f); A[0] = 0;
        for (int k = 0; k < 256; k++) { x[k] = nd(g); uint8_t * b = &bp[(size_t) k*NS]; float d[64]; for (int i = 0; i < 64; i++) d[i] = (x[k] - L[i])*(x[k] - L[i]);
            for (int n = 0; n < NS; n++) { const int u = n & 7, lo = n >> 3; float m = 3e38f; int h = 0; for (int t = 0; t < 8; t++) { const int p = t << (NB - 3) | lo; const float v = A[p] + d[f[p] ^ w[u]]; if (v < m) { m = v; h = t; } } B[n] = m; b[n] = h; }
            A.swap(B); }
        int n = 0; for (int i = 1; i < NS; i++) if (A[i] < A[n]) n = i; E += A[n];
        if (G) for (int k = 255; k >= 0; k--) { const int p = bp[(size_t) k*NS + n] << (NB - 3) | n >> 3, i = f[p] ^ w[n & 7]; (*G)[2*i]++; (*G)[2*i + 1] += x[k]; n = p; }
    }
    return E/(cols*256.0);
}
static void upd(float * T, float * U, std::vector<double> & G) {  // 符号で対称に
    for (int z = 0; z < 60; z++) for (int s = 0; s < 2; s++) { float * A = s ? U : T, * B = s ? T : U; for (int a = 4; a < 8; a++) { double t = 0, n = 0;
        for (int b = 0; b < 8; b++) for (int f = 0; f < 2; f++) { const int a_ = f ? 7 - a : a, k = s ? b*8 + a_ : a_*8 + b; const double r = G[2*k + 1] - G[2*k]*B[b]; t += f ? -r : r; n += G[2*k]; } A[a] = t/(n + 1e-9); A[7 - a] = -A[a]; } }
}
int main(int ac, char ** av) {
    const int NB = atoi(av[1]), tries = atoi(av[2]), cols = atoi(av[3]); const bool add = ac > 4 && atoi(av[4]); std::mutex mu; double best = 1; std::vector<std::thread> th; std::vector<std::pair<double, Code>> R;
    for (int q = 0; q < 2; q++) th.emplace_back([&, q] { std::mt19937 g(7 + q + NB*100);
        for (int t = 0; t < tries; t++) { Code c; for (int i = 0; i < 6; i++) do c.m[i] = g() & ((1u << NB) - 1); while (!c.m[i]);
            unsigned sp[8]; bool ok = true; for (int i = 0; i < 6; i++) c.o[i] = g() & 7; for (int u = 1; u < 8; u++) { int v = 0; for (int i = 0; i < 6; i++) v |= par(u & c.o[i]) << i; if (!v) ok = false; } (void) sp; if (!ok) continue;
            static const float q8[4] = {.157f, .489f, .887f, 1.534f}; const float r = .45f + .15f*(g() % 100)/100, n0 = 1/sqrtf(1 + r*r); float T[8], U[8]; for (int i = 0; i < 4; i++) { T[4 + i] = q8[i]*1.08f*n0; T[3 - i] = -T[4 + i]; U[4 + i] = T[4 + i]*r; U[3 - i] = -U[4 + i]; }
            std::vector<float> L(64); auto mk = [&] { for (int i = 0; i < 64; i++) L[i] = T[i >> 3] + U[i & 7]; }; mk();
            double e = 1; for (int it = 0; it < 7; it++) { std::vector<double> G(128, 0); e = run(c, NB, L, cols, 1 + it, &G, add); if (it == 1 && e > best*1.10) break; upd(T, U, G); mk(); }
            e = run(c, NB, L, cols*2, 99, 0, add); std::lock_guard<std::mutex> l(mu); R.push_back({e, c}); if (e < best) { best = e; printf("%d通り 誤差 %.4f  %x %x %x %x %x %x  自分 %x %x %x %x %x %x  T %.3f %.3f %.3f %.3f  U %.3f %.3f %.3f %.3f\n", 1 << NB, e, c.m[0], c.m[1], c.m[2], c.m[3], c.m[4], c.m[5], c.o[0], c.o[1], c.o[2], c.o[3], c.o[4], c.o[5], T[4], T[5], T[6], T[7], U[4], U[5], U[6], U[7]); fflush(stdout); } } });
    for (auto & t : th) t.join(); return 0;
}
