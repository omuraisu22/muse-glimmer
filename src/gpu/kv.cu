// k と v の重み (ふつうの Q4_K・Q5_K、6656 × 256) の、1〜2語の掛け算。ggml の計算は、1本の行 (26個のまとまり) を順番に読むので、待ち時間ばかりになる (1.2MB に 42us)。
// ここでは、1本の行を 26組 (832本のスレッド) で分けて、いっぺんに読む。1つのブロックが 16行を受け持つ
#include "src/common-arch.cuh"
#include "src/common-context.cuh"
#include "src/common-math.cuh"
template <bool H5> static __device__ __forceinline__ void kv_mv(const uint8_t * __restrict__ x, const block_q8_1 * __restrict__ y, float * __restrict__ dst, const int bpr, const int sy, const int sd) {  // (16, 語数) × 832
    __shared__ float sh[16][26]; constexpr int SZ = H5 ? 176 : 144; const int t = threadIdx.x, lane = t & 31, w = t >> 5, b = lane >> 2, p = 8*(lane & 3), r0 = 16*blockIdx.x;
    const block_q8_1 * yb = y + blockIdx.y*sy + 8*w + b; const uint32_t * yp = (const uint32_t *) (yb->qs + p); const uint2 yq = make_uint2(yp[0], yp[1]);  // 入れ物は 36バイトなので、8バイトの倍数にそろっていない
    const float yd = __low2float(yb->ds), ys = (lane & 3) ? 0.0f : __high2float(yb->ds);
    for (int r = 0; r < 16; r += 4) {
        uint4 h[4]; uint2 q[4], e[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { const uint8_t * a = x + ((size_t) (r0 + r + i)*bpr + w)*SZ; h[i] = *(const uint4 *) a; if constexpr (H5) e[i] = *(const uint2 *) (a + 16 + p); q[i] = *(const uint2 *) (a + (H5 ? 48 : 16) + 32*(b >> 1) + p); }
        float f[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u0 = h[i].y, u1 = h[i].z, u2 = h[i].w, s = b < 4 ? u0 & 0x3f3f3f3fu : (u2 & 0x0f0f0f0fu) | (u0 >> 6 & 0x03030303u) << 4, m = b < 4 ? u1 & 0x3f3f3f3fu : (u2 >> 4 & 0x0f0f0f0fu) | (u1 >> 6 & 0x03030303u) << 4;
            uint32_t v0 = q[i].x >> 4*(b & 1) & 0x0f0f0f0fu, v1 = q[i].y >> 4*(b & 1) & 0x0f0f0f0fu; if constexpr (H5) { v0 |= (e[i].x >> b & 0x01010101u) << 4; v1 |= (e[i].y >> b & 0x01010101u) << 4; }
            half d, n; *(uint16_t *) &d = (uint16_t) h[i].x; *(uint16_t *) &n = (uint16_t) (h[i].x >> 16);
            f[i] = __half2float(d)*(float) (s >> 8*(b & 3) & 255)*yd*(float) __dp4a((int) yq.y, (int) v1, __dp4a((int) yq.x, (int) v0, 0)) - __half2float(n)*(float) (m >> 8*(b & 3) & 255)*ys;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int k = 1; k < 32; k <<= 1) f[i] += __shfl_xor_sync(0xffffffffu, f[i], k);
            if (!lane) sh[r + i][w] = f[i]; }
    }
    __syncthreads(); if (t < 16) { float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 26; ++i) s += sh[t][i];
        dst[(size_t) blockIdx.y*sd + r0 + t] = s; }
}
extern "C" __global__ void kv_q4(const uint8_t * x, const block_q8_1 * y, float * dst, const int bpr, const int sy, const int sd) { kv_mv<false>(x, y, dst, bpr, sy, sd); }
extern "C" __global__ void kv_q5(const uint8_t * x, const block_q8_1 * y, float * dst, const int bpr, const int sy, const int sd) { kv_mv<true>(x, y, dst, bpr, sy, sd); }
