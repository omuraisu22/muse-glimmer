// 単語選びの「見渡し」(全部の単語を 1bit の重みでおおまかに計算する) を、CPU の代わりに GPU で行う。くわしい計算は、今までどおり CPU が上位の単語だけについて行う (src/dll/muse_ffn.c の muse_out_try)
//   fn_oz  最後の正規化の出力から、使う列 (4,608個) を取り出して int8 にし、ビットごとの板 (8枚) に分ける
//   fn_os  1bit の重み (行 × 列) との掛け算。答えは CPU から見えるメモリに書く
#define ON_D 4608
#define ON_W 144  // 32列ずつの組
#define ON_G 36   // 128列ずつの組 (倍率を分ける)
struct __align__(16) on_z { uint32_t pl[ON_W][8]; float sc[ON_G], sz[ON_G]; float base, pad[3]; };
extern "C" __global__ void fn_oz(const float * x, const int64_t s01, const float * mu, const float * cr, const int * idx, on_z * z, float * chk) {  // (語数) × 256
    __shared__ float v[ON_D], m[256]; const int t = threadIdx.x; const float * p = x + blockIdx.x*s01; on_z * o = z + blockIdx.x;
    { float s = 0.0f; for (int i = t; i < 6656; i += 256) s += p[i]*mu[i]; m[t] = s; } for (int i = t; i < ON_D; i += 256) v[i] = p[idx[i]]*cr[i];
    if (t < 16) chk[blockIdx.x*16 + t] = p[t];
    __syncthreads(); for (int h = 128; h; h >>= 1) { if (t < h) m[t] += m[t + h]; __syncthreads(); } if (!t) o->base = m[0];
    if (t < ON_G) { float a = 1e-20f, s = 0.0f; for (int i = 0; i < 128; ++i) a = fmaxf(a, fabsf(v[128*t + i])); const float q = 127.0f/a; for (int i = 0; i < 128; ++i) { const float r = roundf(v[128*t + i]*q); v[128*t + i] = r; s += r; } o->sc[t] = 1.0f/q; o->sz[t] = s; }
    __syncthreads(); if (t < ON_W) { uint32_t w[8] = { 0 }; for (int i = 0; i < 32; ++i) { const int q = (int) v[32*t + i];
#pragma unroll
        for (int b = 0; b < 8; ++b) w[b] |= (uint32_t) (q >> b & 1) << i; }
#pragma unroll
        for (int b = 0; b < 8; ++b) o->pl[t][b] = w[b]; }
}
template <int N> __device__ __forceinline__ void on_scan(const uint4 * B, const on_z * z, const float * rs, float * out, const int V) {
    __shared__ on_z s[N]; const int t = threadIdx.x, lane = t & 31, r = 256*blockIdx.x + t;
    { const uint32_t * a = (const uint32_t *) z; uint32_t * b = (uint32_t *) s; for (int i = t; i < (int) (N*sizeof(on_z)/4); i += 256) b[i] = a[i]; } __syncthreads(); if (r >= V) return;
    float c[N];
#pragma unroll
    for (int n = 0; n < N; ++n) c[n] = 0.0f;
    const uint4 * w = B + (size_t) (r >> 5)*(ON_W/4)*32 + lane;
    for (int g = 0; g < ON_G; ++g, w += 32) {
        const uint4 k = __ldg(w); const uint32_t q[4] = { k.x, k.y, k.z, k.w };
#pragma unroll
        for (int n = 0; n < N; ++n) { int S = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) { const uint4 a = *(const uint4 *) &s[n].pl[4*g + j][0], b = *(const uint4 *) &s[n].pl[4*g + j][4];
                S += __popc(q[j] & a.x) + (__popc(q[j] & a.y) << 1) + (__popc(q[j] & a.z) << 2) + (__popc(q[j] & a.w) << 3) + (__popc(q[j] & b.x) << 4) + (__popc(q[j] & b.y) << 5) + (__popc(q[j] & b.z) << 6) - (__popc(q[j] & b.w) << 7); }
            c[n] += s[n].sc[g]*((float) (2*S) - s[n].sz[g]); }
    }
    const float m = rs[r];
#pragma unroll
    for (int n = 0; n < N; ++n) out[(size_t) n*V + r] = s[n].base + m*c[n];
}
extern "C" __global__ void fn_os1(const uint4 * B, const on_z * z, const float * rs, float * out, const int V) { on_scan<1>(B, z, rs, out, V); }
extern "C" __global__ void fn_os2(const uint4 * B, const on_z * z, const float * rs, float * out, const int V) { on_scan<2>(B, z, rs, out, V); }
extern "C" __global__ void fn_os4(const uint4 * B, const on_z * z, const float * rs, float * out, const int V) { on_scan<4>(B, z, rs, out, V); }
