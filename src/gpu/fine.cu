// 「清書」の GPU 側 (CPU 側は src/fine/fine.c)。ふつうの計算の間にはさむ、小さな計算。受け渡しは、CPU からも見えるメモリ (zero-copy) で行う
//   fn_tap  FFN の入力を、回転して int8 (層ごとに決まった目盛り) にして CPU に渡す
//   fn_pick gate と up の答えから、部品ごとに出力の誤差を予想して、しきい値以上のものを書き出す
//   fn_rms  down の出力の大きさ (正規化で割る数) を覚えておく
//   fn_flag もうすぐ足すので、CPU に「そこまでの分でよい」と知らせる (足す少し前の計算の前にはさむ)
//   fn_add  CPU の答えを待って、回転を戻して足す
// 仕事の番号 n は、GPU のメモリの中で数える (fn_rms で 1 増やす)。ggml は GPU の計算を録画して、そのままくり返すので (CUDA graph)、番号を CPU から渡すことはできない
#include "src/common-arch.cuh"
#include "src/common-context.cuh"
#include "src/common-math.cuh"
#include "rot-signs.h"
#define FNI static __device__ __forceinline__
struct fn_tab_ { uint32_t at, n, seq, pad; };
// 256個 (スレッド1本に1つ) の、128個ずつのアダマール変換
FNI float fn_had(float v, float * s) {
    const int t = threadIdx.x, lane = t & 31;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) { const float o = __shfl_xor_sync(0xffffffffu, v, k); v = (lane & k) ? o - v : v + o; }
    s[t] = v; __syncthreads();
    const float * q = s + (t & 128) + lane; const int g = t >> 5 & 3; const float e = (g & 1) ? q[0] - q[32] : q[0] + q[32], f = (g & 1) ? q[64] - q[96] : q[64] + q[96]; return ((g & 2) ? e - f : e + f)*0.08838834764831845f;
}
extern "C" __global__ void fn_tap(const float * x, int8_t * host, uint32_t * tag, const int64_t s01, const float idy, const uint32_t * st, uint2 * bell, const uint32_t job) {  // (26, 語数) × 256。job: 層 | 語数 << 8
    const uint32_t seq = *st + 1;
    __shared__ float s[256]; __shared__ uint32_t sb[64]; const int t = threadIdx.x, i0 = 256*blockIdx.x + t; float v = x[blockIdx.y*s01 + i0]; if (!(rot_s6656[i0 >> 5] >> (t & 31) & 1)) v = -v;
    v = fn_had(v, s); int q = (int) roundf(v*idy); q = q > 127 ? 127 : q < -127 ? -127 : q; __syncthreads(); ((int8_t *) sb)[t] = (int8_t) q; __syncthreads();
    if (t < 16) ((uint4 *) (host + (size_t) blockIdx.y*6656 + 256*blockIdx.x))[t] = ((const uint4 *) sb)[t];
    __threadfence_system(); __syncthreads(); if (!t) { tag[blockIdx.y*26 + blockIdx.x] = seq; if (!blockIdx.x && !blockIdx.y) bell[seq & 255] = make_uint2(job, seq); __threadfence_system(); }
}
// (RAM にある行の数/256) × 256。a: gate、u: up の答え (語数 × sd)。perm: 行 → 部品の番号、cst: 行ごとの (gate の誤差、up の誤差)。cap: まとまり1つ・1語あたりの上限
// リストは、まとまりごとに、予想した誤差が大きいもの (しきい値の 4倍以上) を先に並べる。時間が足りないときに、CPU が大事なものから片づけられるように
extern "C" __global__ void fn_pick(const float * a, const float * u, const float2 * cst, const uint16_t * perm, uint2 * list, fn_tab_ * tab, const int nt, const int sd, const int cap, const float tau, const uint32_t * st) {
    const uint32_t seq = *st + 1;
    __shared__ uint2 sl[256]; __shared__ int sc[9]; const int t = threadIdx.x, lane = t & 31, w = t >> 5, r = 256*blockIdx.x + t, j_ = perm[r]; const float2 c = cst[r]; const uint32_t at = (uint32_t) blockIdx.x*nt*cap; uint2 * o = list + at; int n = 0, nh = 0; const int lim = nt*cap;
    for (int q = 0; q < 2; ++q) { for (int k = 0; k < nt; ++k) {
        const float a_ = a[(size_t) k*sd + j_], u_ = u[(size_t) k*sd + j_], g = 1.0f/(1.0f + expf(-a_)), d = (g + a_*g*(1.0f - g))*u_, s = a_*g, e = d*d*c.x + s*s*c.y; const bool on = q ? e >= tau && e < 4.0f*tau : e >= 4.0f*tau;
        const uint32_t m = __ballot_sync(0xffffffffu, on); if (!lane) sc[w + 1] = __popc(m); if (!t) sc[0] = 0; __syncthreads();
        int p = __popc(m & ((1u << lane) - 1)); for (int j = 1; j <= w; ++j) p += sc[j]; int all = 0; for (int j = 1; j <= 8; ++j) all += sc[j];
        if (on) { const uint32_t h = (uint32_t) __half_as_ushort(__float2half(a_)) | (uint32_t) __half_as_ushort(__float2half(u_)) << 16; sl[p] = make_uint2((uint32_t) r | (uint32_t) k << 16, h); } __syncthreads();
        if (t < all && n + t < lim) o[n + t] = sl[t]; n += all; __syncthreads();
    } if (!q) nh = n; }
    if (n > lim) n = lim; if (nh > lim) nh = lim; __threadfence_system(); __syncthreads();
    if (!t) { *(uint4 *) (tab + blockIdx.x) = make_uint4(at, (uint32_t) n | (uint32_t) nh << 16, seq, 0u); __threadfence_system(); }
}
extern "C" __global__ void fn_rms(const float * o, const int64_t sd, float * rr, uint32_t * st) {  // (語数) × 256
    const float * p = o + blockIdx.x*sd; float s = 0.0f; for (int i = threadIdx.x; i < 6656; i += 256) s += p[i]*p[i];
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
    __shared__ float sh[8]; if (!(threadIdx.x & 31)) sh[threadIdx.x >> 5] = s; __syncthreads();
    if (!threadIdx.x) { float z = 0.0f; for (int i = 0; i < 8; ++i) z += sh[i]; rr[blockIdx.x] = 1.0f/sqrtf(z/6656.0f + 1e-8f); if (!blockIdx.x) *st += 1; }
}
extern "C" __global__ void fn_flag(const uint32_t * st, uint32_t * hs) { if (!threadIdx.x) { hs[4] = *st; __threadfence_system(); } }
extern "C" __global__ void fn_add(float * x, const float * host, const volatile uint32_t * done, const float * rr, const int64_t s01, uint32_t * st, const uint32_t limit, uint32_t * hs) {  // (26, 語数) × 256。hs: 待った時間 (GPU の時計で 256 ずつ) と回数の合計を、CPU に見せる場所
    const uint32_t seq = *st; __shared__ float s[256]; __shared__ int ok; const int t = threadIdx.x, i0 = 256*blockIdx.x + t;
    if (!t) { if (!blockIdx.x && !blockIdx.y) { hs[4] = seq; __threadfence_system(); } const clock_t c0 = clock(); ok = 1; uint32_t n = 0; for (; (int32_t) (*done - seq) < 0; ++n) { if (n >= limit) { ok = 0; break; } __nanosleep(300); } __threadfence_system(); if (!blockIdx.x && !blockIdx.y) { st[2] += n ? (uint32_t) (clock() - c0) >> 8 : 0u; st[3] += n > 0; hs[0] = st[2]; hs[1] = st[3]; } }
    __syncthreads(); if (!ok) return;
    float v = fn_had(host[(size_t) blockIdx.y*6656 + i0], s); if (!(rot_s6656[i0 >> 5] >> (t & 31) & 1)) v = -v;
    x[blockIdx.y*s01 + i0] += v*rr[blockIdx.y];
}
