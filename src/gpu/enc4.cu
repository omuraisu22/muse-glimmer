// 自作の形式 その2 に圧縮する計算 (enc3 に、行ごとの重さ wt を足したもの。wt が全部同じなら enc3 とほぼ同じ)。GPU では1ブロック=256行×256列を256本のスレッドで。作業場では同じ文を CPU で順番に動かして確かめる
//  列ごとに、256行を1本の並びとして段を選ぶ (256状態、16段)。決まった列の誤差は、後ろの列で打ち消す (H = M D M^T、M は対角1の上三角)
#ifdef __CUDACC__
typedef unsigned char uint8_t; typedef unsigned int uint32_t;
#define KERNEL extern "C" __global__
#define SHARED __shared__
#define PHASE { const int t = threadIdx.x;
#define END } __syncthreads();
#define GRP (blockIdx.x)
#define HOSTARGS
#define DEVFN static inline __device__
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
#endif
#define PW 16  // 誤差をまとめて伝える幅
// 前の状態の上2ビット u と、次の状態 n から、段の番号。前の状態 s = u<<6 | n>>2、自分の2ビット = n & 3
DEVFN int lev_of(int u, int n) {
    const int s = u << 6 | n >> 2, b = [](int v, int k) { return v >> k & 1; }(s, 0), a4 = s >> 6 & 1, b4 = s >> 7 & 1, a3 = s >> 4 & 1, b2 = s >> 3 & 1;
    return 4 * ((n & 3) ^ ((a4 ^ b4) | (b ^ a4) << 1)) + (b2 ^ a4) + 2 * (b ^ a3);
}
// W,F: 行×256 (F は前のブロックからの誤差)、M: 256×256、D: 256、L: 16段。sc: 行ごとの倍率 (0以下なら自分で決める)
// own: 選んだ2ビット (行×256)、E: 誤差 (行×256)、tmp, tmy, tmpo: 作業用 (行×256)
KERNEL void enc4(const float * __restrict__ W, const float * __restrict__ F, const float * __restrict__ M, const float * __restrict__ D, const float * __restrict__ L,
                 float * __restrict__ sc, uint8_t * __restrict__ own, float * __restrict__ E, float * __restrict__ tmp, float * __restrict__ tmy, uint8_t * __restrict__ tmpo, const float * __restrict__ wt, int iters HOSTARGS) {
    SHARED float X[256][PW], Y[256][PW], ca[256], cb[256], cd[256], z[256], A[2][256], s[256], ns[256], bs[256], cost[256], lv[16], wv[256];
    SHARED uint32_t bp[16][256];  // 16歩ぶんの選び (2ビットずつ)
    SHARED uint8_t st[256];
    SHARED float tb[2];
    const size_t g = GRP; W += g * 65536; F += g * 65536; own += g * 65536; E += g * 65536; sc += g * 256; tmp += g * 65536; tmy += g * 65536; tmpo += g * 65536; wt += g * 256;
    PHASE  // 倍率のはじめの値
        float v = sc[t]; if (!(v > 0)) { float a = 0, b = 0; for (int c = 0; c < 256; c++) { const float q = W[t * 256 + c] - F[t * 256 + c]; a += D[c] * q * q; b += D[c]; } v = sqrtf(a / (b + 1e-30f)) + 1e-30f; }
        s[t] = v; bs[t] = 0; if (t < 16) lv[t] = L[t]; if (t == 0) tb[0] = 3e38f;
    END
    for (int it = 0; it < iters; it++) {
        PHASE ca[t] = cb[t] = cd[t] = 0; wv[t] = wt[t] * s[t] * s[t]; END  // z は倍率で割ってあるので、重さに倍率の2乗をかける
        for (int p = 0; p < 256; p += PW) {
            PHASE  // この幅の列への、同じブロックの前の列の分: X = Σ 選んだ段 × M、Y = Σ 重み × M - F。誤差は s X - Y
                float x[PW], y[PW]; for (int l = 0; l < PW; l++) { x[l] = 0; y[l] = it ? tmy[t * 256 + p + l] : -F[t * 256 + p + l]; }
                for (int i = 0; i < p; i++) {
                    const float * m = M + i * 256 + p; const float a = tmp[t * 256 + i];
                    if (it) { for (int l = 0; l < PW; l++) x[l] += a * m[l]; }
                    else { const float b = W[t * 256 + i]; for (int l = 0; l < PW; l++) { x[l] += a * m[l]; y[l] += b * m[l]; } }
                }
                for (int l = 0; l < PW; l++) { X[t][l] = x[l]; Y[t][l] = y[l]; }
            END
            for (int l = 0; l < PW; l++) {
                const int c = p + l;
                PHASE z[t] = (W[t * 256 + c] + Y[t][l]) / s[t] - X[t][l]; A[0][t] = t ? 1e30f : 0.f; END
#ifdef __CUDACC__
                { const int t = threadIdx.x; uint32_t w = 0; int lx[4]; for (int u = 0; u < 4; u++) lx[u] = lev_of(u, t);
                const float l0 = lv[lx[0]], l1 = lv[lx[1]], l2 = lv[lx[2]], l3 = lv[lx[3]]; const int q = t >> 2;
                for (int k = 0; k < 256; k++) {
                    const float * a = A[k & 1]; const float x = z[k], w_ = wv[k];
                    const float c0 = a[q] + w_ * ((x - l0) * (x - l0)), c1 = a[64 + q] + w_ * ((x - l1) * (x - l1)), c2 = a[128 + q] + w_ * ((x - l2) * (x - l2)), c3 = a[192 + q] + w_ * ((x - l3) * (x - l3));
                    const int i0 = c1 < c0, i1 = c3 < c2; const float d0 = i0 ? c1 : c0, d1 = i1 ? c3 : c2; const int j = d1 < d0;
                    A[~k & 1][t] = j ? d1 : d0; w |= (uint32_t) (j ? 2 | i1 : i0) << 2 * (k & 15); if ((k & 15) == 15) { bp[k >> 4][t] = w; w = 0; }
                    __syncthreads();
                } }
#else
                for (int k = 0; k < 256; k++) for (int t = 0; t < 256; t++) {
                    if (!(k & 15)) bp[k >> 4][t] = 0;
                    const float * a = A[k & 1]; const float x = z[k], w_ = wv[k]; const int q = t >> 2; float c[4]; for (int u = 0; u < 4; u++) { const float v = x - lv[lev_of(u, t)]; c[u] = a[u * 64 + q] + w_ * (v * v); }
                    const int i0 = c[1] < c[0], i1 = c[3] < c[2]; const float d0 = i0 ? c[1] : c[0], d1 = i1 ? c[3] : c[2]; const int j = d1 < d0;
                    A[~k & 1][t] = j ? d1 : d0; bp[k >> 4][t] |= (uint32_t) (j ? 2 | i1 : i0) << 2 * (k & 15);
                }
#endif
                PHASE if (t == 0) {  // 一番良い道をさかのぼる
                    int n = 0; float b = A[0][0]; for (int i = 1; i < 256; i++) if (A[0][i] < b) { b = A[0][i]; n = i; }
                    for (int k = 255; k >= 0; k--) { st[k] = n; const int u = bp[k >> 4][n] >> 2 * (k & 15) & 3; n = u << 6 | n >> 2; }
                } END
                PHASE  // 決まった段を、この幅の残りの列に伝える
                    const int n = st[t], u = bp[t >> 4][n] >> 2 * (t & 15) & 3; const float x = lv[lev_of(u, n)], w = W[t * 256 + c];
                    const float xm = x + X[t][l], tm = w + Y[t][l]; ca[t] += D[c] * xm * tm; cb[t] += D[c] * xm * xm; cd[t] += D[c] * tm * tm;
                    tmpo[t * 256 + c] = n & 3; tmp[t * 256 + c] = x; if (!it) tmy[t * 256 + c] = Y[t][l];
                    if (it) { for (int k = l + 1; k < PW; k++) X[t][k] += x * M[c * 256 + p + k]; }
                    else { for (int k = l + 1; k < PW; k++) { const float m = M[c * 256 + p + k]; X[t][k] += x * m; Y[t][k] += w * m; } }
                END
            }
        }
        PHASE const float n = ca[t] > 0 ? ca[t] / (cb[t] + 1e-30f) : s[t]; ns[t] = n; cost[t] = wt[t] * (cd[t] - ca[t] * n); END  // 倍率の決め直し
        PHASE if (t == 0) { float q = 0; for (int i = 0; i < 256; i++) q += cost[i]; tb[1] = q < tb[0] ? 1.f : 0.f; if (q < tb[0]) tb[0] = q; } END
        PHASE  // 行どうしは符号でつながっているので、良くなったかどうかは256行の合計で決める
            if (tb[1] > 0) { bs[t] = ns[t]; for (int c = 0; c < 256; c++) { own[t * 256 + c] = tmpo[t * 256 + c]; E[t * 256 + c] = ns[t] * tmp[t * 256 + c] - W[t * 256 + c]; } }
            s[t] = ns[t];
        END
    }
    PHASE sc[t] = bs[t]; END
}
