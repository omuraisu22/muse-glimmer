// 入力 (小数) を、符号 → 128個ずつのアダマール変換 (大きさは 1/√128 倍) → 32個ごとの int8 に直す。ggml の quantize_q8_1 と同じ引数・同じ入れ物
#include "src/common-arch.cuh"
#include "src/common-context.cuh"
#include "src/common-math.cuh"
#include "src/quantize-types.cuh"
#include "rot-signs.h"
// LAY 0: block_q8_1 (1〜8語)。1 と 2: block_q8_1_mmq (まとめて計算。倍率は 1 なら小数、2 なら 16bit の小数と合計)
template <int LAY>
static __device__ __forceinline__ void rot(const float * __restrict__ x, void * __restrict__ vy, const int64_t s01, const int64_t ne0, const int64_t ne1) {
    __shared__ float s[256];
    const int t = threadIdx.x, lane = t & 31; const int64_t i0 = 256*(int64_t) blockIdx.x + t, i1 = blockIdx.y;
    if (blockIdx.z) return;  // 使わない
    float v = x[i1*s01 + i0];
    const uint32_t w = ne0 == 6656 ? rot_s6656[i0 >> 5] : ne0 == 4096 ? rot_s4096[i0 >> 5] : rot_s19968[i0 >> 5];
    if (!(w >> lane & 1)) v = -v;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) { const float o = __shfl_xor_sync(0xffffffffu, v, k); v = (lane & k) ? o - v : v + o; }
    s[t] = v; __syncthreads();
    { const float * q = s + (t & 128) + lane; const int g = t >> 5 & 3; const float e = (g & 1) ? q[0] - q[32] : q[0] + q[32], f = (g & 1) ? q[64] - q[96] : q[64] + q[96]; v = ((g & 2) ? e - f : e + f)*0.08838834764831845f; }
    float m = fabsf(v);
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
    const float d = m/127.0f; const int q = m == 0.0f ? 0 : (int) roundf(v/d); int u = q;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) u += __shfl_xor_sync(0xffffffffu, u, k);
    if constexpr (LAY == 0) { block_q8_1 * b = (block_q8_1 *) vy + (i1*ne0 + i0)/32; b->qs[lane] = (int8_t) q; if (!lane) b->ds = make_half2(d, d*u); }
    else {
        block_q8_1_mmq * b = (block_q8_1_mmq *) vy + (i0 >> 7)*ne1 + i1; const int g = t >> 5 & 3; b->qs[t & 127] = (int8_t) q;
        if (!lane) { if constexpr (LAY == 1) b->d4[g] = d; else b->ds4[g] = make_half2(d, d*u); }
    }
}
extern "C" __global__ void rot_q8(const float * x, block_q8_1 * y, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03, const int64_t ne0, const uint32_t ne1, const uint3 ne2) { rot<0>(x, y, s01, ne0, ne1); }
extern "C" __global__ void rot_m1(const float * x, void * y, const int64_t s01, const int64_t ne0, const int64_t ne1) { rot<1>(x, y, s01, ne0, ne1); }
extern "C" __global__ void rot_m2(const float * x, void * y, const int64_t s01, const int64_t ne0, const int64_t ne1) { rot<2>(x, y, s01, ne0, ne1); }
