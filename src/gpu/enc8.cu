// 2枚重ね (1.5bit の符号 × 2) を、2枚いっしょに選ぶ圧縮。enc7 と同じ流れで、列ごとに、256行を1本の並びとして選ぶ。決まった列の誤差は、後ろの列で打ち消す
//  1枚目の状態 (256通り) ごとに、良い道を2本ずつ残す (2本は、2枚目の状態が違うもの)。スレッド1本が、1枚目の状態1つを受け持つ
#ifdef __CUDACC__
typedef unsigned char uint8_t; typedef unsigned short uint16_t; typedef unsigned int uint32_t;
#define KERNEL extern "C" __global__
#define SHARED __shared__
#define PHASE { const int t = threadIdx.x;
#define END } __syncthreads();
#define GRP (blockIdx.x)
#define HOSTARGS
#define DEVFN static inline __device__
#define MINE(T, n) T n
#define MINE1(T, n, k) T n[k]
#define I_(a) a
#else
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#define KERNEL extern "C"
#define SHARED static thread_local
#define PHASE for (int t = 0; t < 256; t++) {
#define END }
#define GRP grp_
#define HOSTARGS , int grp_
#define DEVFN static inline
#define __restrict__ __restrict
#define MINE(T, n) static thread_local T n[256]
#define MINE1(T, n, k) static thread_local T n[256][k]
#define I_(a) a[t]
#endif
#define PW 16  // 誤差をまとめて伝える幅
DEVFN int par_(int v) { v ^= v >> 8; v ^= v >> 4; v ^= v >> 2; v ^= v >> 1; return v & 1; }
DEVFN int lvE(int w) { return par_(w & 0xe6) | par_(w & 0x54) << 1 | (par_(w & 0x13c) ^ (w & 1)) << 2; }        // w = 前の状態 << 1 | 自分の1ビット
DEVFN int lvO(int w) { return par_(w & 0x90) | (par_(w & 0x264) ^ (w & 1)) << 1 | (par_(w & 0x360) ^ (w >> 1 & 1)) << 2; }  // w = 前の状態 << 2 | 自分の2ビット
struct best2 { float c0, c1; int t0, t1, d0, d1; };  // 良いほうから2つ: 誤差、2枚目の状態、たどり方
DEVFN void put2(best2 & b, const float c, const int t, const int d) {
    if (c < b.c0) { if (t != b.t0) { b.c1 = b.c0; b.t1 = b.t0; b.d1 = b.d0; } b.c0 = c; b.t0 = t; b.d0 = d; }
    else if (c < b.c1 && t != b.t0) { b.c1 = c; b.t1 = t; b.d1 = d; }
}
// W,F: 行×256 (F は前のブロックからの誤差)、M: 256×256、D: 256、L: 16段。sc1, sc2: 行ごとの倍率 (返り値)、own1, own2: 選んだビット、E: 誤差。tmp1, tmp2, tmy, to1, to2: 作業用。wt: 行の重さ。r1, r2: 倍率のはじめの値 (目標の大きさの何倍か)
KERNEL void enc8(const float * __restrict__ W, const float * __restrict__ F, const float * __restrict__ M, const float * __restrict__ D, const float * __restrict__ L,
                 float * __restrict__ sc1, float * __restrict__ sc2, uint8_t * __restrict__ own1, uint8_t * __restrict__ own2, float * __restrict__ E, float * __restrict__ tmp1, float * __restrict__ tmp2, float * __restrict__ tmy,
                 uint8_t * __restrict__ to1, uint8_t * __restrict__ to2, const float * __restrict__ wt, float r1, float r2, int iters HOSTARGS) {
    SHARED uint16_t bp[128][256];  // たどり方。2行ぶんを16ビットに: 偶数行 3ビット×2、奇数行 5ビット×2
    SHARED float A[2][256][2], tE[512], tO[1024], z[256], cost[256], tb[2], s2s[256], wts[256]; SHARED uint8_t B[2][256][2]; SHARED uint16_t w1[256], w2[256];
    MINE1(float, X1, PW); MINE1(float, X2, PW); MINE1(float, Y, PW); MINE(float, s1); MINE(float, s2); MINE(float, n1); MINE(float, n2); MINE(float, b1); MINE(float, b2); MINE(float, aa); MINE(float, ab); MINE(float, bb); MINE(float, at); MINE(float, bt); MINE(float, tt);
    const size_t g = GRP; W += g * 65536; F += g * 65536; own1 += g * 65536; own2 += g * 65536; E += g * 65536; sc1 += g * 256; sc2 += g * 256; tmp1 += g * 65536; tmp2 += g * 65536; tmy += g * 65536; to1 += g * 65536; to2 += g * 65536; wt += g * 256;
    PHASE
        float a = 0, b = 0; for (int c = 0; c < 256; c++) { const float q = W[t * 256 + c] - F[t * 256 + c]; a += D[c] * q * q; b += D[c]; }
        const float v = sqrtf(a / (b + 1e-30f)) + 1e-30f; I_(s1) = r1 * v; I_(s2) = r2 * v; I_(b1) = I_(b2) = 0; wts[t] = wt[t]; if (t == 0) tb[0] = 3e38f;
        for (int i = t; i < 512; i += 256) tE[i] = L[lvE(i)];
        for (int i = t; i < 1024; i += 256) tO[i] = L[8 + lvO(i)];
    END
    for (int it = 0; it < iters; it++) {
        PHASE I_(aa) = I_(ab) = I_(bb) = I_(at) = I_(bt) = I_(tt) = 0; s2s[t] = I_(s2); END
        for (int p = 0; p < 256; p += PW) {
            PHASE  // 同じブロックの前の列の分: X = Σ 選んだ段 × M (1枚目と2枚目)、Y = Σ 重み × M - F。誤差は s1 X1 + s2 X2 - Y
                float x[PW], u[PW], y[PW]; for (int l = 0; l < PW; l++) { x[l] = u[l] = 0; y[l] = it ? tmy[t * 256 + p + l] : -F[t * 256 + p + l]; }
                for (int i = 0; i < p; i++) {
                    const float * m = M + i * 256 + p; const float a = tmp1[t * 256 + i], b = tmp2[t * 256 + i];
                    if (it) { for (int l = 0; l < PW; l++) { x[l] += a * m[l]; u[l] += b * m[l]; } }
                    else { const float q = W[t * 256 + i]; for (int l = 0; l < PW; l++) { x[l] += a * m[l]; u[l] += b * m[l]; y[l] += q * m[l]; } }
                }
                for (int l = 0; l < PW; l++) { I_(X1)[l] = x[l]; I_(X2)[l] = u[l]; I_(Y)[l] = y[l]; }
            END
            for (int l = 0; l < PW; l++) {
                const int c = p + l;
                PHASE z[t] = W[t * 256 + c] + I_(Y)[l] - I_(s1) * I_(X1)[l] - I_(s2) * I_(X2)[l]; cost[t] = I_(s1); A[0][t][0] = t ? 1e30f : 0.f; A[0][t][1] = 1e30f; B[0][t][0] = B[0][t][1] = 0; END
#ifdef __CUDACC__
                { const int t = threadIdx.x;
#else
                for (int k = 0; k < 256; k++) for (int t = 0; t < 256; t++) {
#endif
                    const float e0 = L[lvE(t)], e1 = L[lvE(256 | t)]; float o[4]; for (int h = 0; h < 4; h++) o[h] = L[8 + lvO(h << 8 | t)];  // 前の状態 = h を上に付けて、自分のビットを落としたもの
#ifdef __CUDACC__
                    uint32_t w_ = 0;
                    for (int k = 0; k < 256; k++) {
#endif
                        const int q = k & 1; const float x = z[k], sa = cost[k], sb = s2s[k], wv = wts[k]; best2 b = { 3e38f, 3e38f, -1, -1, 0, 0 };
                        if (q) {
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (int h = 0; h < 4; h++) { const int pr = h << 6 | t >> 2; const float y = x - sa * o[h];
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (int i = 0; i < 2; i++) { const float a = A[1][pr][i]; const int s = B[1][pr][i]; const float * T = tO + 4 * s;
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (int v = 0; v < 4; v++) { const float d = y - sb * T[v]; put2(b, a + wv * (d * d), (s << 2 | v) & 255, h | i << 2 | v << 3); } } }
                        } else {
#ifdef __CUDACC__
#pragma unroll
#endif
                            for (int h = 0; h < 2; h++) { const int pr = h << 7 | t >> 1; const float y = x - sa * (h ? e1 : e0);
#ifdef __CUDACC__
#pragma unroll
#endif
                                for (int i = 0; i < 2; i++) { const float a = A[0][pr][i]; const int s = B[0][pr][i];
#ifdef __CUDACC__
#pragma unroll
#endif
                                    for (int v = 0; v < 2; v++) { const float d = y - sb * tE[2 * s + v]; put2(b, a + wv * (d * d), (s << 1 | v) & 255, h | i << 1 | v << 2); } } }
                        }
                        A[q ^ 1][t][0] = b.c0; A[q ^ 1][t][1] = b.c1; B[q ^ 1][t][0] = b.t0; B[q ^ 1][t][1] = b.t1;
#ifdef __CUDACC__
                        if (q) bp[k >> 1][t] = (uint16_t) (w_ | b.d0 << 6 | b.d1 << 11); else w_ = b.d0 | b.d1 << 3;
                        __syncthreads();
                    }
                }
#else
                        if (q) bp[k >> 1][t] |= b.d0 << 6 | b.d1 << 11; else bp[k >> 1][t] = b.d0 | b.d1 << 3;
                }
#endif
                PHASE if (t == 0) {  // 一番良い道をさかのぼって、2枚の窓 (前の状態と自分のビット) を求める
                    int n = 0, j = 0; float b = 3e38f; for (int i = 0; i < 256; i++) for (int e = 0; e < 2; e++) if (A[0][i][e] < b) { b = A[0][i][e]; n = i; j = e; }
                    for (int k = 255; k >= 0; k--) { const int v = bp[k >> 1][n];
                        if (k & 1) { const int d = v >> (6 + 5 * j) & 31, h = d & 3; w1[k] = h << 8 | n; w2[k] = d >> 3; j = d >> 2 & 1; n = h << 6 | n >> 2; }
                        else { const int d = v >> 3 * j & 7, h = d & 1; w1[k] = h << 8 | n; w2[k] = d >> 2; j = d >> 1 & 1; n = h << 7 | n >> 1; } }
                    int s = 0; for (int k = 0; k < 256; k++) { const int w = s << (k & 1 ? 2 : 1) | w2[k]; w2[k] = w; s = w & 255; }
                } END
                PHASE  // 決まった段を、この幅の残りの列に伝える
                    const int a = w1[t], b = w2[t]; const float x = t & 1 ? L[8 + lvO(a)] : L[lvE(a)], u = t & 1 ? tO[b] : tE[b], w = W[t * 256 + c], d = D[c];
                    const float xm = x + I_(X1)[l], um = u + I_(X2)[l], tm = w + I_(Y)[l]; I_(aa) += d * xm * xm; I_(ab) += d * xm * um; I_(bb) += d * um * um; I_(at) += d * xm * tm; I_(bt) += d * um * tm; I_(tt) += d * tm * tm;
                    to1[t * 256 + c] = t & 1 ? a & 3 : a & 1; to2[t * 256 + c] = t & 1 ? b & 3 : b & 1; tmp1[t * 256 + c] = x; tmp2[t * 256 + c] = u; if (!it) tmy[t * 256 + c] = I_(Y)[l];
                    for (int k = l + 1; k < PW; k++) { const float m = M[c * 256 + p + k]; I_(X1)[k] += x * m; I_(X2)[k] += u * m; if (!it) I_(Y)[k] += w * m; }
                END
            }
        }
        PHASE  // 2つの倍率の決め直し (最小二乗)。2枚がほとんど同じ形で決まらないときは、そのまま
            const float dt = I_(aa) * I_(bb) - I_(ab) * I_(ab); float a = I_(s1), b = I_(s2);
            if (dt > 1e-4f * I_(aa) * I_(bb)) { const float a_ = (I_(at) * I_(bb) - I_(bt) * I_(ab)) / dt, b_ = (I_(bt) * I_(aa) - I_(at) * I_(ab)) / dt; if (a_ > 0 && b_ > 0) { a = a_; b = b_; } }
            I_(n1) = a; I_(n2) = b; cost[t] = wt[t] * (I_(tt) - 2 * (a * I_(at) + b * I_(bt)) + a * a * I_(aa) + 2 * a * b * I_(ab) + b * b * I_(bb));
        END
        PHASE if (t == 0) { float q = 0; for (int i = 0; i < 256; i++) q += cost[i]; tb[1] = q < tb[0] ? 1.f : 0.f; if (q < tb[0]) tb[0] = q; } END
        PHASE
            if (tb[1] > 0) { I_(b1) = I_(n1); I_(b2) = I_(n2); for (int c = 0; c < 256; c++) { own1[t * 256 + c] = to1[t * 256 + c]; own2[t * 256 + c] = to2[t * 256 + c]; E[t * 256 + c] = I_(n1) * tmp1[t * 256 + c] + I_(n2) * tmp2[t * 256 + c] - W[t * 256 + c]; } }
            I_(s1) = I_(n1); I_(s2) = I_(n2);
        END
    }
    PHASE sc1[t] = I_(b1); sc2[t] = I_(b2); END
}
