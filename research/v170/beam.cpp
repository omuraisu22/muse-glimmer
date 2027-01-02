// 2枚重ね (1.5bit の符号 2つの和) を、2枚いっしょに選ぶと誤差がどこまで減るか。正規分布の数 1列 = 256行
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
// 状態 s (8ビット) から、自分のビット u を足した次の状態 n: 偶数行 n = (s<<1|u)&255 で、h = s>>7
static float V[2][256][4]; static uint8_t N[2][256][4];
int main(int ac, char ** av) {
    const int M = atoi(av[1]), cols = atoi(av[2]); const float r2 = atof(av[3]), s1 = ac > 4 ? atof(av[4]) : 1.0f; const int nt = 2;
    const float a[4] = {17*1.6805f/126, 37*1.6805f/126, 65*1.6805f/126, 1.6805f}, b[4] = {8*1.6976f/127, 40*1.6976f/127, 67*1.6976f/127, 1.6976f}; float L[2][8];
    for (int i = 0; i < 4; i++) { L[0][3 - i] = -a[i]; L[0][4 + i] = a[i]; L[1][3 - i] = -b[i]; L[1][4 + i] = b[i]; }
    for (int s = 0; s < 256; s++) for (int u = 0; u < 4; u++) { if (u < 2) { const int n = (s << 1 | u) & 255; N[0][s][u] = n; V[0][s][u] = L[0][levE(s >> 7, n)]; } const int n = (s << 2 | u) & 255; N[1][s][u] = n; V[1][s][u] = L[1][levO(s >> 6, n)]; }
    std::vector<double> err(nt); std::vector<std::thread> th;
    for (int q = 0; q < nt; q++) th.emplace_back([&, q] {
        std::mt19937 g(100 + q); std::normal_distribution<float> nd; std::vector<float> best(65536); std::vector<int> mark(65536, -1);
        std::vector<std::pair<float, uint32_t>> cur, nx; double E = 0; int tick = 0;
        for (int c = 0; c < cols; c++) {
            cur.assign(1, {0.f, 0u});
            for (int k = 0; k < 256; k++) {
                const float x = nd(g); const int o = k & 1, B = o ? 4 : 2; tick++; nx.clear();
                for (auto & e : cur) { const int p = e.second >> 8, r = e.second & 255;
                    for (int u = 0; u < B; u++) { const float y = x - s1*V[o][p][u]; const uint32_t hi = (uint32_t) N[o][p][u] << 8;
                        for (int v = 0; v < B; v++) { const float d = y - s1*r2*V[o][r][v], f = e.first + d*d; const uint32_t t = hi | N[o][r][v];
                            if (mark[t] != tick) { mark[t] = tick; best[t] = f; nx.push_back({f, t}); } else if (f < best[t]) best[t] = f; } } }
                for (auto & e : nx) e.first = best[e.second];
                if ((int) nx.size() > M) { std::nth_element(nx.begin(), nx.begin() + M, nx.end()); nx.resize(M); }
                cur.swap(nx);
            }
            float m = 1e30f; for (auto & e : cur) m = std::min(m, e.first); E += m;
        }
        err[q] = E;
    });
    for (auto & t : th) t.join();
    double E = 0; for (double e : err) E += e; printf("残す数 %d 比 %.3f 倍率 %.2f: 誤差 %.4f\n", M, r2, s1, E/(nt*cols*256.0)); return 0;
}
