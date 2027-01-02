// 入力 (小数) を、符号 → 128個ずつのアダマール変換 (大きさは 1/√128 倍) → 32個ごとの int8 に直す。ggml の quantize_q8_1 と同じ引数・同じ入れ物
#include "src/common-arch.cuh"
#include "src/common-context.cuh"
#include "src/common-math.cuh"
#include "src/quantize-types.cuh"
#include "src/quantize.cuh"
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

// 3〜24語の、K の形式 (k と v) の計算 (mmq-few) 用。スレッド1本が4個を受け持ち、32本で128個 (回転の1まとまり)。並びは ggml の quantize_mmq_few_q8_1 と同じ
template <bool SUM>
static __device__ __forceinline__ void rotfew(const float * __restrict__ x, int4 * __restrict__ vy, const int64_t ne00, const int64_t s01, const int ne1) {
    const int64_t i0 = ((int64_t) blockDim.x*blockIdx.y + threadIdx.x)*4; const int lane = threadIdx.x & 31; if (i0 >= ne00) return;
    float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if ((int) blockIdx.x < ne1) { const float4 a = *(const float4 *) (x + blockIdx.x*s01 + i0); v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; }
    const uint32_t w = (ne00 == 6656 ? rot_s6656[i0 >> 5] : ne00 == 4096 ? rot_s4096[i0 >> 5] : rot_s19968[i0 >> 5]) >> (i0 & 31);
#pragma unroll
    for (int j = 0; j < 4; ++j) if (!(w >> j & 1)) v[j] = -v[j];
    { const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3]; v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d; }
#pragma unroll
    for (int k = 1; k < 32; k <<= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float o = __shfl_xor_sync(0xffffffffu, v[j], k); v[j] = (lane & k) ? o - v[j] : v[j] + o; }
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) { v[j] *= 0.08838834764831845f; m = fmaxf(m, fabsf(v[j])); }
#pragma unroll
    for (int k = 1; k < 8; k <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
    const float d = m/127.0f; int q[4], u = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) { q[j] = m == 0.0f ? 0 : (int) roundf(v[j]/d); u += q[j]; }
    const int g = blockIdx.x % MMQ_FEW_NCOLS, iu = i0 % 256, s = iu/32, k = iu % 32; int4 * yg = vy + ((i0/256)*(gridDim.x/MMQ_FEW_NCOLS) + blockIdx.x/MMQ_FEW_NCOLS)*MMQ_FEW_Q8_1_INT4;
    ((uint32_t *) (yg + (s/2)*32 + 4*g + (k % 16)/4))[2*(s % 2) + k/16] = (uint32_t) (q[0] & 255) | (uint32_t) (q[1] & 255) << 8 | (uint32_t) (q[2] & 255) << 16 | (uint32_t) (q[3] & 255) << 24;
    if constexpr (SUM) {
#pragma unroll
        for (int z = 1; z < 8; z <<= 1) u += __shfl_xor_sync(0xffffffffu, u, z);
    }
    if (k == 0) { int4 * ds = yg + 4*32 + 4*(g/2) + s/2; if constexpr (SUM) ((half2 *) ds)[2*(s % 2) + g % 2] = make_half2(d, d*u); else ((float *) ds)[2*(s % 2) + g % 2] = d; }
}
extern "C" __global__ void rot_few1(const float * x, int4 * y, const int64_t ne00, const int64_t s01, const int ne1) { rotfew<false>(x, y, ne00, s01, ne1); }
extern "C" __global__ void rot_few2(const float * x, int4 * y, const int64_t ne00, const int64_t s01, const int ne1) { rotfew<true>(x, y, ne00, s01, ne1); }
