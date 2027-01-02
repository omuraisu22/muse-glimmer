// 「清書」の GPU 側 (CPU 側は src/fine/fine.c)。ふつうの計算の間にはさむ、小さな計算。受け渡しは、CPU からも見えるメモリ (zero-copy) で行う
//   fn_tap  FFN の入力を、回転して int8 (層ごとに決まった目盛り) にして CPU に渡す
//   fn_pick gate と up の答えから、部品ごとに出力の誤差を予想して、しきい値以上のものを書き出す
//   fn_rms  down の出力の大きさ (正規化で割る数) を覚えておく
//   fn_flag もうすぐ足すので、CPU に「そこまでの分でよい」と知らせる (足す少し前の計算の前にはさむ)
//   fn_add  CPU の答えを待って、回転を戻して足す
// 計算の数を減らすため、1〜8語のときは、まとめたものを使う:
//   fn_in   fn_add ＋ FFN や注意の入力の正規化 (ggml の rms_norm_f32) ＋ 回転と int8 化 (rot_q8) ＋ fn_tap
//   fn_mid  FFN の出口の正規化と足し算 (ggml の rms_norm_f32) ＋ fn_rms
//   fn_pick は、1語のときは gate と up の計算の中で行う (fast.cuh の fn_pk)
// 仕事の番号 n は、GPU のメモリの中で数える (fn_rms か fn_mid で 1 増やす)。ggml は GPU の計算を録画して、そのままくり返すので (CUDA graph)、番号を CPU から渡すことはできない
#include "src/common-arch.cuh"
#include "src/common-context.cuh"
#include "src/common-math.cuh"
#include "rot-signs.h"
#define FNI static __device__ __forceinline__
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
// 78 × 256。a: gate、u: up の答え (語数 × sd)。inv: 部品 → RAM の何行目か、cst: 部品ごとの (gate の誤差、up の誤差。RAM にない部品は 0)。cap: まとまり1つ・1語あたりの上限
// リストは、まとまりごとに、予想した誤差が大きいもの (しきい値の 4倍以上) を先に並べる。時間が足りないときに、CPU が大事なものから片づけられるように
extern "C" __global__ void fn_pick(const float * a, const float * u, const float2 * cst, const uint16_t * inv, uint2 * list, fn_tab_ * tab, const int nt, const int sd, const int cap, const float tau, const uint32_t * st) {
    const uint32_t seq = *st + 1;
    __shared__ uint2 sl[256]; __shared__ int sc[9]; const int t = threadIdx.x, lane = t & 31, w = t >> 5, j_ = 256*blockIdx.x + t, r = inv[j_]; const float2 c = cst[j_]; const uint32_t at = (uint32_t) blockIdx.x*nt*cap; uint2 * o = list + at; int n = 0, nh = 0; const int lim = nt*cap;
    for (int q = 0; q < 2; ++q) { for (int k = 0; k < nt; ++k) {
        const float a_ = a[(size_t) k*sd + j_], u_ = u[(size_t) k*sd + j_], g = 1.0f/(1.0f + expf(-a_)), d = (g + a_*g*(1.0f - g))*u_, s = a_*g, e = d*d*c.x + s*s*c.y; const bool on = q ? e >= tau && e < 4.0f*tau : e >= 4.0f*tau;
        const uint32_t m = __ballot_sync(0xffffffffu, on); if (!lane) sc[w + 1] = __popc(m); if (!t) sc[0] = 0; __syncthreads();
        int p = __popc(m & ((1u << lane) - 1)); for (int j = 1; j <= w; ++j) p += sc[j]; int all = 0; for (int j = 1; j <= 8; ++j) all += sc[j];
        if (on) { const uint32_t h = (uint32_t) __half_as_ushort(__float2half(a_)) | (uint32_t) __half_as_ushort(__float2half(u_)) << 16; sl[p] = make_uint2((uint32_t) r | (uint32_t) k << 16, h); } __syncthreads();
        if (t < all && n + t < lim) o[n + t] = sl[t]; n += all; __syncthreads();
    } if (!q) nh = n; }
    if (n > lim) n = lim; if (nh > lim) nh = lim; __threadfence_system(); __syncthreads();
    if (!t) { *(uint4 *) (tab + blockIdx.x) = make_uint4(at, (uint32_t) n | (uint32_t) nh << 16, seq, gridDim.x); __threadfence_system(); }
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
// 128個 (32本 × 4個ずつ) のアダマール変換
FNI void fn_had4(float (&v)[4], const int lane) {
    { const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3]; v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d; }
#pragma unroll
    for (int k = 1; k < 32; k <<= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float o = __shfl_xor_sync(0xffffffffu, v[j], k); v[j] = (lane & k) ? o - v[j] : v[j] + o; }
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= 0.08838834764831845f;
}
struct fn_in_ {
    float * x, * dst; const float * mul; block_q8_1 * q; int64_t sx; float eps; int32_t add, tap;  // add 1: 「清書」の分、2: 「あと足し」の分 (待った時間を別に数える)
    const float * host; const volatile uint32_t * done; const float * rr; uint32_t * st, * hs; uint32_t limit;  // 足す分
    uint32_t job; int8_t * hy; uint32_t * tag; uint2 * bell; float idy;  // CPU に渡す分
};
extern "C" __global__ void fn_in(const fn_in_ P) {  // (語数) × 832。1つの組 (32本) が 256個を受け持つ
    __shared__ float sh[26]; __shared__ int ok; const int t = threadIdx.x, lane = t & 31, w = t >> 5, row = blockIdx.x, f = 64*w + lane; const uint32_t seq = *P.st; float4 * px = (float4 *) (P.x + row*P.sx); float4 x[2]; uint32_t sg[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) { x[g] = px[f + 32*g]; sg[g] = rot_s6656[8*w + 4*g + (lane >> 3)] >> (4*lane & 31); }
    if (P.add) {
        if (!t) { if (!row) { P.hs[4] = seq; __threadfence_system(); } const clock_t c0 = clock(); ok = 1; uint32_t n = 0; for (; (int32_t) (*P.done - seq) < 0; ++n) { if (n >= P.limit) { ok = 0; break; } __nanosleep(300); } __threadfence_system(); if (!row) { const int j = P.add == 2 ? 10 : 2; P.st[j] += n ? (uint32_t) (clock() - c0) >> 8 : 0u; P.st[j + 1] += n > 0; uint32_t * hs = P.hs + (P.add == 2 ? 8 : 0); hs[0] = P.st[j]; hs[1] = P.st[j + 1]; if (P.add == 2 && !ok) hs[2] = seq; } }
        __syncthreads();
        if (ok) { const float r = P.rr[row]; const float4 * ph = (const float4 *) (P.host + (size_t) row*6656); float4 h[2];
#pragma unroll
            for (int g = 0; g < 2; ++g) h[g] = ph[f + 32*g];
#pragma unroll
            for (int g = 0; g < 2; ++g) { float v[4] = { h[g].x, h[g].y, h[g].z, h[g].w }; fn_had4(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) if (!(sg[g] >> j & 1)) v[j] = -v[j];
                x[g].x += v[0]*r; x[g].y += v[1]*r; x[g].z += v[2]*r; x[g].w += v[3]*r; px[f + 32*g] = x[g]; } }
    }
    float s = 0.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) s += x[g].x*x[g].x + x[g].y*x[g].y + x[g].z*x[g].z + x[g].w*x[g].w;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
    if (!lane) sh[w] = s; __syncthreads(); s = 0.0f;
#pragma unroll
    for (int i = 0; i < 26; ++i) s += sh[i];
    const float z = rsqrtf(s/6656.0f + P.eps); const float4 * pm = (const float4 *) P.mul; float4 * po = (float4 *) (P.dst + (size_t) row*6656);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const float4 m = pm[f + 32*g]; float v[4] = { z*x[g].x*m.x, z*x[g].y*m.y, z*x[g].z*m.z, z*x[g].w*m.w }; po[f + 32*g] = make_float4(v[0], v[1], v[2], v[3]);
#pragma unroll
        for (int j = 0; j < 4; ++j) if (!(sg[g] >> j & 1)) v[j] = -v[j];
        fn_had4(v, lane); float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int k = 1; k < 8; k <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, k));
        const float d = a/127.0f; int q[4], u = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) { q[j] = a == 0.0f ? 0 : (int) roundf(v[j]/d); u += q[j]; }
#pragma unroll
        for (int k = 1; k < 8; k <<= 1) u += __shfl_xor_sync(0xffffffffu, u, k);
        block_q8_1 * b = P.q + row*208 + 8*w + 4*g + (lane >> 3); ((uint32_t *) b->qs)[lane & 7] = (uint32_t) (q[0] & 255) | (uint32_t) (q[1] & 255) << 8 | (uint32_t) (q[2] & 255) << 16 | (uint32_t) (q[3] & 255) << 24; if (!(lane & 7)) b->ds = make_half2(d, d*u);
        if (P.tap) { uint32_t o = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) { int e = (int) roundf(v[j]*P.idy); e = e > 127 ? 127 : e < -127 ? -127 : e; o |= (uint32_t) (e & 255) << 8*j; }
            ((uint32_t *) (P.hy + (size_t) row*6656))[f + 32*g] = o; }
    }
    if (P.tap) { __threadfence_system(); __syncwarp(); if (!lane) { P.tag[row*26 + w] = seq + 1; if (!w && !row) P.bell[seq + 1 & 255] = make_uint2(P.job, seq + 1); __threadfence_system(); } }
}
extern "C" __global__ void fn_mid(const float * x, float * dst, const int64_t sx, const float eps, const float * mul, const float * add, const int64_t sa, float * rr, uint32_t * st) {  // (語数) × 832
    __shared__ float sh[26]; const int t = threadIdx.x, row = blockIdx.x; const float4 * p = (const float4 *) (x + row*sx), * m = (const float4 *) mul, * a = (const float4 *) (add + row*sa); float4 * o = (float4 *) (dst + (size_t) row*6656), v[2], k[2], b[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) { const int i = t + 832*g; v[g] = p[i]; k[g] = m[i]; b[g] = a[i]; }
    float s = 0.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) s += v[g].x*v[g].x + v[g].y*v[g].y + v[g].z*v[g].z + v[g].w*v[g].w;
#pragma unroll
    for (int j = 1; j < 32; j <<= 1) s += __shfl_xor_sync(0xffffffffu, s, j);
    if (!(t & 31)) sh[t >> 5] = s; __syncthreads(); s = 0.0f;
#pragma unroll
    for (int i = 0; i < 26; ++i) s += sh[i];
    const float z = rsqrtf(s/6656.0f + eps);
#pragma unroll
    for (int g = 0; g < 2; ++g) o[t + 832*g] = make_float4(z*v[g].x*k[g].x + b[g].x, z*v[g].y*k[g].y + b[g].y, z*v[g].z*k[g].z + b[g].z, z*v[g].w*k[g].w + b[g].w);
    if (!t) { rr[row] = z; if (!row) *st += 1; }
}
// ---- 「分け合い」(src/part): FFN の部品の一部を CPU が受け持つ。入力は fn_in か fn_tap で渡す。CPU の答えは、FFN の出口の正規化の前に足す
// 仕事の番号は st[0] + 1。全部の語の組が足し終わったら (st[1] で数える)、番号を 1 進める
#define PT_WAIT(row0) do { const clock_t c0 = clock(); ok = 1; uint32_t n = 0; for (; (int32_t) (*done - seq) < 0; ++n) { if (n >= limit) { ok = 0; break; } __nanosleep(300); } __threadfence_system(); if (row0) { st[2] += n ? (uint32_t) (clock() - c0) >> 8 : 0u; st[3] += n > 0; hs[0] = st[2]; hs[1] = st[3]; if (!ok) hs[2] = seq; } } while (0)
#define PT_NEXT(nb) do { __syncthreads(); if (!threadIdx.x && atomicAdd(st + 1, 1u) == (uint32_t) (nb) - 1) { st[1] = 0; __threadfence(); st[0] = seq; __threadfence(); } } while (0)
struct pt_mid_ { const float * x; float * dst; const float * mul, * add, * host; const volatile uint32_t * done; uint32_t * st, * hs; int64_t sx, sa; float eps; uint32_t limit; };
extern "C" __global__ void pt_mid(const pt_mid_ P) {  // (語数) × 832。CPU の答えを足す ＋ 正規化 ＋ 足し算 (ggml の rms_norm_f32)
    __shared__ float sh[26]; __shared__ int ok; const int t = threadIdx.x, row = blockIdx.x; uint32_t * st = P.st, * hs = P.hs; const volatile uint32_t * done = P.done; const uint32_t seq = st[0] + 1, limit = P.limit; if (!t) PT_WAIT(!row); __syncthreads();
    const float4 * p = (const float4 *) (P.x + row*P.sx), * h = (const float4 *) (P.host + (size_t) row*6656), * m = (const float4 *) P.mul, * a = (const float4 *) (P.add + row*P.sa); float4 * o = (float4 *) (P.dst + (size_t) row*6656), v[2], k[2], b[2], c[2]; const float z_ = ok ? 1.0f : 0.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) { const int i = t + 832*g; v[g] = p[i]; c[g] = h[i]; k[g] = m[i]; b[g] = a[i]; }
    float s = 0.0f;
#pragma unroll
    for (int g = 0; g < 2; ++g) { v[g].x += z_*c[g].x; v[g].y += z_*c[g].y; v[g].z += z_*c[g].z; v[g].w += z_*c[g].w; s += v[g].x*v[g].x + v[g].y*v[g].y + v[g].z*v[g].z + v[g].w*v[g].w; }
#pragma unroll
    for (int j = 1; j < 32; j <<= 1) s += __shfl_xor_sync(0xffffffffu, s, j);
    if (!(t & 31)) sh[t >> 5] = s; __syncthreads(); s = 0.0f;
#pragma unroll
    for (int i = 0; i < 26; ++i) s += sh[i];
    const float z = rsqrtf(s/6656.0f + P.eps);
#pragma unroll
    for (int g = 0; g < 2; ++g) o[t + 832*g] = make_float4(z*v[g].x*k[g].x + b[g].x, z*v[g].y*k[g].y + b[g].y, z*v[g].z*k[g].z + b[g].z, z*v[g].w*k[g].w + b[g].w);
    PT_NEXT(gridDim.x);
}
extern "C" __global__ void pt_add(float * x, const float * host, const volatile uint32_t * done, const int64_t sx, uint32_t * st, uint32_t * hs, const uint32_t limit) {  // (26, 語数) × 256
    __shared__ int ok; const uint32_t seq = st[0] + 1; const int i0 = 256*blockIdx.x + threadIdx.x; if (!threadIdx.x) PT_WAIT(!blockIdx.x && !blockIdx.y); __syncthreads();
    if (ok) x[blockIdx.y*sx + i0] += host[(size_t) blockIdx.y*6656 + i0];
    PT_NEXT(gridDim.x*gridDim.y);
}
