// 読み出しの速さくらべ (試作)。活性は q8_1 (32個ごとに 半精度の倍率2つ + int8 x 32)
//  v15: 1.5bit、1024状態の XOR 符号。2行で3語 (偶数行 A、奇数行 B,C)。4行ごとに 6語の面。最後に 128行ずつアダマール変換
//  v20: 2bit、1024状態。1行2語
//  ex2 / ex15: EXL3 mul1 と同じ計算 (16bit の番号 × 定数 のバイトの合計)
#include <stdint.h>
#include <cuda_fp16.h>
#define FI static __device__ __forceinline__
struct q81 { half d, s; int8_t q[32]; };
#define LO 0x241b0d07u
#define HI 0x7f554134u
FI uint32_t perm(uint32_t x, uint32_t y, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(s)); return r; }
FI int dp(uint32_t a, int b, int c) { int r; asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
FI uint32_t x3(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }

// 4つのビット面 → 32個の積和
FI int dotp(uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, const int * u) {
    const uint32_t c0 = (p0 & 0x55555555u) | ((p1 << 1) & 0xaaaaaaaau), c1 = ((p0 >> 1) & 0x55555555u) | (p1 & 0xaaaaaaaau);
    const uint32_t d0 = (p2 & 0x55555555u) | ((p3 << 1) & 0xaaaaaaaau), d1 = ((p2 >> 1) & 0x55555555u) | (p3 & 0xaaaaaaaau);
    uint32_t n[4];
    n[0] = (c0 & 0x33333333u) | ((d0 << 2) & 0xccccccccu); n[1] = (c1 & 0x33333333u) | ((d1 << 2) & 0xccccccccu);
    n[2] = ((c0 >> 2) & 0x33333333u) | (d0 & 0xccccccccu); n[3] = ((c1 >> 2) & 0x33333333u) | (d1 & 0xccccccccu);
    int p = 0, m = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t v = n[k], w = v ^ 0x88888888u;
        p = dp(perm(LO, HI, w), u[2*k], p); m = dp(perm(LO, HI, v), u[2*k], m);
        p = dp(perm(LO, HI, w >> 16), u[2*k + 1], p); m = dp(perm(LO, HI, v >> 16), u[2*k + 1], m);
    }
    return p - m;
}
// 4行ぶんの値を、ワープの中で足す
FI float sum4(const float * v) {
    const bool o1 = threadIdx.x & 1, o2 = threadIdx.x & 2;
    float e = o1 ? v[1] : v[0], f = o1 ? v[3] : v[2];
    e += __shfl_xor_sync(0xffffffffu, o1 ? v[0] : v[1], 1); f += __shfl_xor_sync(0xffffffffu, o1 ? v[2] : v[3], 1);
    float g = o2 ? f : e; g += __shfl_xor_sync(0xffffffffu, o2 ? e : f, 2);
    g += __shfl_xor_sync(0xffffffffu, g, 4); g += __shfl_xor_sync(0xffffffffu, g, 8); g += __shfl_xor_sync(0xffffffffu, g, 16);
    return g;
}
template <bool B, class X, class Y> struct pick { typedef X type; }; template <class X, class Y> struct pick<false, X, Y> { typedef Y type; };
struct h15 { uint32_t a[3], b[4], c[4]; };  // 前の行: a[0] が1つ前の組の偶数行…
// 偶数行の窓: bit0=自分, 1,2=1組前の奇数行(b,c), 3=1組前の偶数行, 4,5=2組前の奇数行, 6=2組前の偶数行, 7,8=3組前, 9, 10,11=4組前
// 奇数行の窓: bit0,1=自分(b,c), 2=同じ組の偶数行, 3,4=1組前の奇数行, 5=1組前の偶数行, 6,7=2組前, 8, 9,10=3組前, 11=3組前の偶数行
FI void pair15(uint32_t A, uint32_t B, uint32_t C, h15 & h, const int * u, int & s0, int & s1) {
    { // 偶数行: d6=1,2,4,6,7  e20=5,9,10,11  302=1,8,9  862=1,5,6,11
        const uint32_t p0 = x3(x3(h.b[0], h.c[0], h.b[1]), h.a[1], h.b[2]), p1 = x3(x3(h.c[1], h.a[2], h.b[3]), h.c[3], 0), p2 = x3(h.b[0], h.c[2], h.a[2]), p3 = x3(x3(A, h.b[0], h.c[1]), h.a[1], h.c[3]);
        s0 = dotp(p0, p1, p2, p3, u);
    }
    { // 奇数行: 810=4,11  11c=2,3,4,8  84=2,7  f00=8,9,10,11
        const uint32_t p0 = h.c[0] ^ h.a[2], p1 = x3(x3(A, h.b[0], h.c[0]), h.a[1], 0), p2 = x3(B, A, h.c[1]), p3 = x3(x3(C, h.a[1], h.b[2]), h.c[2], h.a[2]);
        s1 = dotp(p0, p1, p2, p3, u);
    }
    h.a[2] = h.a[1]; h.a[1] = h.a[0]; h.a[0] = A;
    h.b[3] = h.b[2]; h.b[2] = h.b[1]; h.b[1] = h.b[0]; h.b[0] = B;
    h.c[3] = h.c[2]; h.c[2] = h.c[1]; h.c[1] = h.c[0]; h.c[0] = C;
}
// 1.5bit、8段、256状態。段の番号 3ビット → 符号つき int8 を prmt 1回で引く
FI int dps(uint32_t a, int b, int c) { int r; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
FI uint32_t bsel(uint32_t a, uint32_t b, uint32_t m) { return (a & m) | (b & ~m); }
template <uint32_t TLO, uint32_t THI>
FI int dotp8(uint32_t p0, uint32_t p1, uint32_t p2, const int * u) {
    const uint32_t c0 = bsel(p0, p1 << 1, 0x55555555u), c1 = bsel(p0 >> 1, p1, 0x55555555u), d0 = p2 & 0x55555555u, d1 = (p2 >> 1) & 0x55555555u;
    uint32_t n[4]; n[0] = bsel(c0, d0 << 2, 0x33333333u); n[1] = bsel(c1, d1 << 2, 0x33333333u); n[2] = bsel(c0 >> 2, d0, 0x33333333u); n[3] = bsel(c1 >> 2, d1, 0x33333333u);
    int s = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) { s = dps(perm(TLO, THI, n[k]), u[2*k], s); s = dps(perm(TLO, THI, n[k] >> 16), u[2*k + 1], s); }
    return s;
}
struct h15e { uint32_t a[2], b[3], c[3]; };
FI void pair15e(uint32_t A, uint32_t B, uint32_t C, h15e & h, const int * u, int & s0, int & s1) {
    // 偶数行: e6 = b0 c0 c1 a1 b2、54 = c0 b1 a1、13c = c0 a0 b1 c1 c2 (+自分)
    s0 = dotp8<0xefdbbf82u, 0x7e412511u>(x3(x3(h.b[0], h.c[0], h.c[1]), h.a[1], h.b[2]), x3(h.c[0], h.b[1], h.a[1]), x3(x3(A, h.c[0], h.a[0]), x3(h.b[1], h.c[1], h.c[2]), 0), u);
    // 奇数行: 90 = c0 c1、264 = A a0 b1 b2 (+自分 B)、360 = a0 b1 a1 b2 (+自分 C)
    const uint32_t q = x3(h.a[0], h.b[1], h.b[2]);
    s1 = dotp8<0xf8d8bd81u, 0x7f432808u>(h.c[0] ^ h.c[1], x3(B, A, q), x3(C, h.a[1], q), u);
    h.a[1] = h.a[0]; h.a[0] = A; h.b[2] = h.b[1]; h.b[1] = h.b[0]; h.b[0] = B; h.c[2] = h.c[1]; h.c[1] = h.c[0]; h.c[0] = C;
}
struct h20 { uint32_t a[5], b[5]; };
// 2bit: 708=3,8,9,10  5c=2,3,4,6  560=5,6,8,10  82c=2,3,5,11 (bit0=a, 1=b, 2=1行前のa, 3=1行前のb …)
FI int row20(uint32_t A, uint32_t B, h20 & h, const int * u) {
    const uint32_t p0 = x3(x3(h.b[0], h.a[3], h.b[3]), h.a[4], 0), p1 = x3(x3(h.a[0], h.b[0], h.a[1]), h.a[2], 0), p2 = x3(x3(A, h.b[1], h.a[2]), h.a[3], h.a[4]), p3 = x3(x3(B, h.a[0], h.b[0]), h.b[1], h.b[4]);
#pragma unroll
    for (int i = 4; i > 0; --i) { h.a[i] = h.a[i - 1]; h.b[i] = h.b[i - 1]; }
    h.a[0] = A; h.b[0] = B;
    return dotp(p0, p1, p2, p3, u);
}
#define STEP 128
// K: 15 = 1.5bit、20 = 2bit。FUSE: ゲートと up をいっしょに。wrap: 読む行を、この行数でくり返す (キャッシュに入れて、計算だけの速さを見る)
template <int K, bool FUSE, bool ROT, int UNR>
FI void mv(const uint32_t * x, const uint32_t * gate, const q81 * y, float * dst, const float * sv, const float * svg, int nch, int wrap) {
    extern __shared__ float sh[];
    const int nw = blockDim.y, c = 32*threadIdx.y + threadIdx.x; const int r0 = 256*blockIdx.x;
    const bool live = c < nch; const int wp = K == 20 ? 8 : 6;  // 4行ぶんの語数
    int u[8]; float ds = 0; { const q81 * q = y + (live ? c : 0); for (int i = 0; i < 8; ++i) u[i] = ((const int *) q->q)[i]; if (live) ds = __half2float(q->d); }
    typename pick<K == 15, h15, typename pick<K == 16, h15e, h20>::type>::type h = {}, hg = {};
    const size_t rr = wrap ? r0 % wrap : r0;
    const uint32_t * p = x + rr/4*(size_t) wp*nch, * pg = gate + rr/4*(size_t) wp*nch;
    const int nm = FUSE ? 2 : 1;
    for (int r = 0; r < 256; r += STEP) {
#pragma unroll UNR
        for (int i = 0; i < STEP; i += 4) {
#pragma unroll
            for (int z = 0; z < (FUSE ? 2 : 1); ++z) {
                const uint32_t * P = z ? pg : p; auto & H = z ? hg : h; float v[4] = {0, 0, 0, 0};
                if (live) {
                    int s[4];
                    const uint2 w0 = ((const uint2 *) P)[c], w1 = ((const uint2 *) P)[nch + c], w2 = ((const uint2 *) P)[2*nch + c];
                    if constexpr (K == 15) { pair15(w0.x, w0.y, w1.x, H, u, s[0], s[1]); pair15(w1.y, w2.x, w2.y, H, u, s[2], s[3]); }
                    else if constexpr (K == 16) { pair15e(w0.x, w0.y, w1.x, H, u, s[0], s[1]); pair15e(w1.y, w2.x, w2.y, H, u, s[2], s[3]); }
                    else { const uint2 w3 = ((const uint2 *) P)[3*nch + c]; s[0] = row20(w0.x, w0.y, H, u); s[1] = row20(w1.x, w1.y, H, u); s[2] = row20(w2.x, w2.y, H, u); s[3] = row20(w3.x, w3.y, H, u); }
#pragma unroll
                    for (int k = 0; k < 4; ++k) v[k] = (float) s[k]*ds;
                }
                const float o = sum4(v);
                if (threadIdx.x < 4) sh[(z*nw + threadIdx.y)*STEP + i + threadIdx.x] = o;
            }
            p += wp*nch; pg += wp*nch;
        }
        __syncthreads();
        if (c < STEP) {
            float a[2] = {0, 0};
#pragma unroll
            for (int z = 0; z < (FUSE ? 2 : 1); ++z) for (int k = 0; k < nw; ++k) a[z] += sh[(z*nw + k)*STEP + c];
            __syncwarp();
#pragma unroll
            for (int z = 0; z < 2; ++z) sh[2*nw*STEP*(FUSE ? 1 : 0) + (FUSE ? 0 : nw*STEP) + z*STEP + c] = a[z];
        }
        __syncthreads();
        float * t = sh + nm*nw*STEP;
        if (ROT) {
            // 先頭の4ワープだけが変換する。ほかは待つ
#pragma unroll
            for (int z = 0; z < (FUSE ? 2 : 1); ++z) {
                float * s = t + z*STEP; float v = 0;
                if (c < 128) { v = s[c];
#pragma unroll
                    for (int k = 1; k < 32; k <<= 1) { const float o = __shfl_xor_sync(0xffffffffu, v, k); v = (c & k) ? o - v : v + o; } s[c] = v; }
                __syncthreads();
                float w = 0; if (c < 128) { const int b = c & 31; const float q0 = s[b], q1 = s[b + 32], q2 = s[b + 64], q3 = s[b + 96]; const int g = c >> 5; const float e = (g & 1) ? q0 - q1 : q0 + q1, f = (g & 1) ? q2 - q3 : q2 + q3; w = (g & 2) ? e - f : e + f; }
                __syncthreads(); if (c < 128) s[c] = w; __syncthreads();
            }
        }
        if (c < 128) { float s = t[c]*sv[r0 + r + c]; if constexpr (FUSE) { const float g = t[STEP + c]*svg[r0 + r + c]; s *= g/(1.0f + expf(-g)); } dst[r0 + r + c] = s; }
        __syncthreads();
    }
}
#define KER(n, K, F, R, U) extern "C" __global__ void n(const uint32_t * x, const uint32_t * gate, const q81 * y, float * dst, const float * sv, const float * svg, int nch, int wrap) { mv<K, F, R, U>(x, gate, y, dst, sv, svg, nch, wrap); }
KER(v15, 15, false, true, 1) KER(v15g, 15, true, true, 1) KER(v20, 20, false, true, 1) KER(v20g, 20, true, true, 1) KER(v20u, 20, false, true, 4) KER(v20gu, 20, true, true, 4)
KER(v8, 16, false, true, 1) KER(v8g, 16, true, true, 1) KER(v8u, 16, false, true, 4) KER(v8gu, 16, true, true, 4) KER(v8g0, 16, true, false, 4) KER(v20g0, 20, true, false, 4)

// 入力側: 倍率 → 128個ずつのアダマール変換 → 32個ごとに int8 にする
extern "C" __global__ void actin(const float * x, const float * su, q81 * y, int n) {
    extern __shared__ float s[]; const int t = threadIdx.x, b = blockIdx.x*128; float v = x[b + t]*su[b + t];
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) { const float o = __shfl_xor_sync(0xffffffffu, v, k); v = (t & k) ? o - v : v + o; }
    s[t] = v; __syncthreads();
    { const int b2 = t & 31; const float q0 = s[b2], q1 = s[b2 + 32], q2 = s[b2 + 64], q3 = s[b2 + 96]; const int g = t >> 5; const float e = (g & 1) ? q0 - q1 : q0 + q1, f = (g & 1) ? q2 - q3 : q2 + q3; v = (g & 2) ? e - f : e + f; }
    float m = fabsf(v);
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
    q81 * o = y + (b + t)/32; const float id = m > 0 ? 127.0f/m : 0; o->q[t & 31] = (int8_t) __float2int_rn(v*id); if (!(t & 31)) o->d = __float2half(m/127.0f);
}

// EXL3 の形の計算。枠 16x16。1スレッドが 8個 (2行 x 4列) を受け持つ。活性は、列ごとに int8 を4つ並べた語を共有メモリに置く
// 行 128本・列 256本を 1ワープが受け持ち、ブロック = 8ワープ
template <int K2>
FI void ex(const uint32_t * x, const int8_t * y, float * dst, int kb, int wrap) {
    extern __shared__ uint32_t sp[];  // 列 256本ぶんの、int8 を4つ並べた語
    const int t = threadIdx.x, w = threadIdx.y; const int tw = 4*K2;  // 1枠の語数
    const size_t rb = blockIdx.x; const size_t rr = wrap ? rb % (wrap/128) : rb;
    int acc[2] = {0, 0};
    for (int k = 0; k < kb; ++k) {
        const int id = w*32 + t;
        if (id < 256) sp[id] = 0x01010101u*(uint8_t) y[k*256 + id];
        __syncthreads();
        const uint32_t * p = x + ((rr*kb + k)*8 + w)*16*tw;  // この帯 (16行) の 16枠
#pragma unroll 1
        for (int q = 0; q < 16; ++q) {
            const int f0 = (4*t*K2 + K2/2 + 128*K2 - 16) % (128*K2), wi = f0 >> 5, of = f0 & 31;
            const uint32_t a = p[q*tw + wi], b = p[q*tw + (wi + 1) % tw], c = K2 > 4 ? p[q*tw + (wi + 2) % tw] : 0;
            const uint32_t * s = sp + q*16 + 2*(t & 3);
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int bi = of + z*K2; const uint32_t v = bi < 32 ? __funnelshift_l(b, a, bi) : __funnelshift_l(c, b, bi - 32);
                const uint32_t s0 = v >> 16, s1 = (v >> (16 - (K2 + 1)/2)) & 0xffffu;
                acc[z >> 1] = dp(s0*0x83DCD12Du, s[8*(z & 1)], acc[z >> 1]); acc[z >> 1] = dp(s1*0x83DCD12Du, s[8*(z & 1) + 1], acc[z >> 1]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int k = 1; k < 4; k <<= 1) { acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], k); acc[1] += __shfl_xor_sync(0xffffffffu, acc[1], k); }
    if (!(t & 3)) { const size_t r = blockIdx.x*128 + w*16 + t/4; dst[r] = (float) acc[0]; dst[r + 8] = (float) acc[1]; }
}
#define KEX(n, K2) extern "C" __global__ void n(const uint32_t * x, const int8_t * y, float * dst, int kb, int wrap) { ex<K2>(x, y, dst, kb, wrap); }
KEX(ex15, 3) KEX(ex20, 4) KEX(ex30, 6)
