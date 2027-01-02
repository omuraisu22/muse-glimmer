// 自作の形式の掛け算 (GPU)。スレッド1本が、入力32個をレジスタに持ったまま、RB 行を上から順に計算する。4行ぶんの読み出しを全部始めてから計算する
//   F15: 1.56bit (p15.cuh の1枚)   F30: 3.06bit (2枚重ね)   F20: 2.06bit (tr3.cuh。4行ずつまとめて置く新しい並び)
#include "src/common-arch.cuh"
#include "src/common-context.cuh"
#include "src/common-math.cuh"
#include "src/unary.cuh"
#include "src/vecdotq.cuh"
#include "src/mm.cuh"
#include "p15.cuh"
#define FI static __device__ __forceinline__

// z: いつも 0 だが、コンパイラは知らない数。はじめに使う語に混ぜて、4つの読み出しを全部始めてから計算に入るようにする
struct F15 {
    static constexpr int FB = 200; static constexpr float UNIT = 1.0f;
    struct In { uint32_t w[6]; uint2 d; }; struct H { p15_hist h; };
    FI void load(const uint8_t * r, const int bpr, const int nch, const int c, const uint32_t z, In & q) {
        q.d = ((const uint2 *) r)[c >> 3]; const uint2 * p = (const uint2 *) (r + 8*bpr) + c; const uint2 a = p[0], b = p[nch], e = p[2*nch];
        q.w[0] = a.x ^ (z & p15_x3(b.x, e.x, q.d.x)); q.w[1] = a.y; q.w[2] = b.x; q.w[3] = b.y; q.w[4] = e.x; q.w[5] = e.y;
    }
    FI void warm(const uint8_t * r, const int bpr, const int nch, const int c, H & k) {  // 並びの途中から始めるとき、前の3組のビットを読み直す
        p15_hist & h = k.h; const uint2 * a = (const uint2 *) (r - FB*bpr + 8*bpr) + c, * q = (const uint2 *) (r - 2*FB*bpr + 8*bpr) + c; const uint2 w0 = a[0], w1 = a[nch], w2 = a[2*nch], e2 = q[2*nch];
        h.a[0] = w1.y; h.b[0] = w2.x; h.c[0] = w2.y; h.a[1] = w0.x; h.b[1] = w0.y; h.c[1] = w1.x; h.b[2] = e2.x; h.c[2] = e2.y;
    }
    template <int NC> FI void rows(const In & q, const uint32_t (&lo)[2], H & k, const int (&u)[NC][8], const float (&ds)[NC], float (&v)[NC][4]) {
        int s[4][NC]; p15_pair<NC>(lo, q.w[0], q.w[1], q.w[2], k.h, u, s[0], s[1]); p15_pair<NC>(lo, q.w[3], q.w[4], q.w[5], k.h, u, s[2], s[3]);
#pragma unroll
        for (int i = 0; i < 4; ++i) { half e; *(uint16_t *) &e = (uint16_t) ((i & 2 ? q.d.y : q.d.x) >> 16*(i & 1)); const float a = __half2float(e);
#pragma unroll
            for (int j = 0; j < NC; ++j) v[j][i] = (float) s[i][j]*(a*ds[j]); }
    }
};
struct F30 {
    static constexpr int FB = 392; static constexpr float UNIT = P15_UNIT;
    struct In { uint32_t w[12]; uint2 d; }; struct H { p15_hist h[2]; };
    FI void load(const uint8_t * r, const int bpr, const int nch, const int c, const uint32_t z, In & q) {
        q.d = ((const uint2 *) r)[c >> 3]; const uint4 * p = (const uint4 *) (r + 8*bpr) + c; const uint4 a = p[0], b = p[nch], e = p[2*nch];
        q.w[0] = a.x ^ (z & p15_x3(b.x, e.x, q.d.x)); q.w[1] = a.y; q.w[2] = a.z; q.w[3] = a.w; q.w[4] = b.x; q.w[5] = b.y; q.w[6] = b.z; q.w[7] = b.w; q.w[8] = e.x; q.w[9] = e.y; q.w[10] = e.z; q.w[11] = e.w;
    }
    FI void warm(const uint8_t * r, const int bpr, const int nch, const int c, H & k) {
        p15_hist (&h)[2] = k.h; const uint4 * a = (const uint4 *) (r - FB*bpr + 8*bpr) + c, * b = (const uint4 *) (r - 2*FB*bpr + 8*bpr) + c; const uint4 w0 = a[0], w1 = a[nch], w2 = a[2*nch], e1 = b[nch], e2 = b[2*nch];
        h[0].a[0] = w1.z; h[0].b[0] = w1.w; h[0].c[0] = w2.x; h[0].a[1] = w0.x; h[0].b[1] = w0.y; h[0].c[1] = w0.z; h[0].b[2] = e1.w; h[0].c[2] = e2.x;
        h[1].a[0] = w2.y; h[1].b[0] = w2.z; h[1].c[0] = w2.w; h[1].a[1] = w0.w; h[1].b[1] = w1.x; h[1].c[1] = w1.y; h[1].b[2] = e2.z; h[1].c[2] = e2.w;
    }
    template <int NC> FI void rows(const In & q, const uint32_t (&lo)[2], H & k, const int (&u)[NC][8], const float (&ds)[NC], float (&v)[NC][4]) {
        int s[4][NC], t[4][NC];
        p15_pair<NC>(lo, q.w[0], q.w[1], q.w[2], k.h[0], u, s[0], s[1]); p15_pair<NC>(lo, q.w[3], q.w[4], q.w[5], k.h[1], u, t[0], t[1]);
        p15_pair<NC>(lo, q.w[6], q.w[7], q.w[8], k.h[0], u, s[2], s[3]); p15_pair<NC>(lo, q.w[9], q.w[10], q.w[11], k.h[1], u, t[2], t[3]);
#pragma unroll
        for (int i = 0; i < 4; ++i) { float a, b; p15_scale2(i & 2 ? q.d.y : q.d.x, i & 1, a, b);
#pragma unroll
            for (int j = 0; j < NC; ++j) v[j][i] = ((float) s[i][j]*a + (float) t[i][j]*b)*ds[j]; }
    }
};
// 2.06bit: 4行で [256個ごとに、4行ぶんの倍率 16bit × 4][(A0 B0 A1 B1) を32個ごとに][(A2 B2 A3 B3) を32個ごとに]
struct F20 {
    static constexpr int FB = 264; static constexpr float UNIT = 1.0f;
    struct In { uint32_t a[4], b[4]; uint2 d; }; struct H { uint32_t a[4], b[4]; };  // H: [0] が4行前、[3] が1行前
    FI void load(const uint8_t * r, const int bpr, const int nch, const int c, const uint32_t z, In & q) {
        q.d = ((const uint2 *) r)[c >> 3]; const uint4 * p = (const uint4 *) (r + 8*bpr) + c; const uint4 x = p[0], y = p[nch];
        q.a[0] = x.x ^ (z & (y.x ^ q.d.x)); q.b[0] = x.y; q.a[1] = x.z; q.b[1] = x.w; q.a[2] = y.x; q.b[2] = y.y; q.a[3] = y.z; q.b[3] = y.w;
    }
    FI void warm(const uint8_t * r, const int bpr, const int nch, const int c, H & h) {
        const uint4 * p = (const uint4 *) (r - FB*bpr + 8*bpr) + c; const uint4 x = p[0], y = p[nch];
        h.a[0] = x.x; h.b[0] = x.y; h.a[1] = x.z; h.b[1] = x.w; h.a[2] = y.x; h.b[2] = y.y; h.a[3] = y.z; h.b[3] = y.w;
    }
    template <int NC> FI void rows(const In & q, const uint32_t (&lo)[2], H & h, const int (&u)[NC][8], const float (&ds)[NC], float (&v)[NC][4]) {
        uint32_t a[8], b[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) { a[i] = h.a[i]; b[i] = h.b[i]; a[4 + i] = q.a[i]; b[4 + i] = q.b[i]; }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t a0 = a[4 + i], b0 = b[4 + i], a1 = a[3 + i], a3 = a[1 + i], a4 = a[i], b2 = b[2 + i], b4 = b[i], t = b0 ^ a1;
            const uint32_t p3 = t ^ a4, p0 = ~(b2 ^ t), p1 = ~(a3 ^ b0 ^ a4), p2 = ~(a0 ^ b4 ^ t);
            const uint32_t c0 = p15_sel<0x55555555u>(p0, p1 << 1), c1 = p15_sel<0x55555555u>(p0 >> 1, p1), d0 = p15_sel<0x55555555u>(p2, p3 << 1), d1 = p15_sel<0x55555555u>(p2 >> 1, p3);
            uint32_t n[4] = { p15_sel<0x33333333u>(c0, d0 << 2), p15_sel<0x33333333u>(c1, d1 << 2), p15_sel<0x33333333u>(c0 >> 2, d0), p15_sel<0x33333333u>(c1 >> 2, d1) };
            int p[NC], m[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) p[j] = m[j] = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t w = n[k] ^ 0x88888888u, p0_ = p15_perm(lo[0], TR3_MAG_HI, w), p1_ = p15_perm(lo[0], TR3_MAG_HI, w >> 16), m0_ = p15_perm(lo[0], TR3_MAG_HI, n[k]), m1_ = p15_perm(lo[0], TR3_MAG_HI, n[k] >> 16);
#pragma unroll
                for (int j = 0; j < NC; ++j) { p[j] = p15_dp(p0_, u[j][2*k], p[j]); m[j] = p15_dp(m0_, u[j][2*k], m[j]); p[j] = p15_dp(p1_, u[j][2*k + 1], p[j]); m[j] = p15_dp(m1_, u[j][2*k + 1], m[j]); }
            }
            half e; *(uint16_t *) &e = (uint16_t) ((i & 2 ? q.d.y : q.d.x) >> 16*(i & 1)); const float s = __half2float(e);
#pragma unroll
            for (int j = 0; j < NC; ++j) v[j][i] = (float) (p[j] - m[j])*(s*ds[j]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) { h.a[i] = a[4 + i]; h.b[i] = b[4 + i]; }
    }
};
template <class F> FI void tab(uint32_t (&lo)[2], const uint32_t z) { lo[0] = P15_LO0 + z; lo[1] = P15_LO1 + z; }
template <> __device__ __forceinline__ void tab<F20>(uint32_t (&lo)[2], const uint32_t z) { lo[0] = TR3_MAG_LO + z; lo[1] = 0; }

template <int NC> FI void sum4(const float (&v)[NC][4], float (&out)[NC]) {  // 32本の合計。スレッド 0〜3 が、その4行
    const bool o1 = threadIdx.x & 1, o2 = threadIdx.x & 2;
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float e = o1 ? v[j][1] : v[j][0], f = o1 ? v[j][3] : v[j][2];
        e += __shfl_xor_sync(0xffffffffu, o1 ? v[j][0] : v[j][1], 1); f += __shfl_xor_sync(0xffffffffu, o1 ? v[j][2] : v[j][3], 1);
        float g = o2 ? f : e; g += __shfl_xor_sync(0xffffffffu, o2 ? e : f, 2);
        g += __shfl_xor_sync(0xffffffffu, g, 4); g += __shfl_xor_sync(0xffffffffu, g, 8); g += __shfl_xor_sync(0xffffffffu, g, 16);
        out[j] = g;
    }
}
#define FSTEP 64
// 「清書」で直す部品を選ぶ (1語のとき。fine.cu の fn_pick と同じ)。cst: 部品ごとの (gate の誤差、up の誤差)、inv: 部品 → RAM の何行目か。まとまり (256行) ごとに、大事なものから並べて書き出す
struct fn_tab_ { uint32_t at, n, seq, pad; };
struct fn_pk { const float2 * cst; const uint16_t * inv; uint2 * list; fn_tab_ * tab; const uint32_t * st; float tau; int32_t cap; };
template <class F, int NC, bool FUSE, int RB, bool PK = false>
FI void fmv(const uint8_t * __restrict__ x, const uint8_t * __restrict__ gate, const block_q8_1 * __restrict__ y, float * __restrict__ dst, const int bpr, const int nch, const int sy, const int sd, const int glu, float * __restrict__ side = nullptr, const fn_pk * pk = nullptr) {  // PK: pk の部品選びも行う。side: FUSE のとき、up と gate の答えも別々に書く (「清書」用)
    extern __shared__ float sh[];
    const int nw = blockDim.y, c = 32*threadIdx.y + threadIdx.x, r0 = RB*blockIdx.x, fb = F::FB*bpr; const bool live = c < nch; const int cc = live ? c : 0;
    const uint32_t z = threadIdx.x >> 5; uint32_t lo[2]; tab<F>(lo, z);
    int u[NC][8]; float ds[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const block_q8_1 * q = y + j*sy + cc;
#pragma unroll
        for (int i = 0; i < 8; ++i) u[j][i] = get_int_b4(q->qs, i);
        ds[j] = live ? __low2float(q->ds)*F::UNIT : 0.0f;
    }
    typename F::H h = {}, k = {};
    const uint8_t * p = x + (size_t) (r0/4)*fb, * pg = gate + (FUSE ? (size_t) (r0/4)*fb : 0);
    if constexpr (RB < 256) if (r0 & 255) { F::warm(p, bpr, nch, cc, h); if constexpr (FUSE) F::warm(pg, bpr, nch, cc, k); }
    __shared__ uint2 ls[2][2][PK ? RB/2 : 1]; __shared__ int lc[2][PK ? 2 : 1]; int ln[2] = { 0, 0 };  // 大事なもの・そのほか × 2組 (1組が 32行ずつ受け持つ)
    for (int r = 0; r < RB; r += FSTEP) {
        for (int i = 0; i < FSTEP; i += 4) {
            float o[NC]; typename F::In q;
#pragma unroll
            for (int g = 0; g < (FUSE ? 2 : 1); ++g) {
                F::load(g ? pg : p, bpr, nch, cc, z, q); float v[NC][4];
                if (live) F::template rows<NC>(q, lo, g ? k : h, u, ds, v);
                else {
#pragma unroll
                    for (int j = 0; j < NC; ++j)
#pragma unroll
                        for (int l = 0; l < 4; ++l) v[j][l] = 0.0f;
                }
                sum4<NC>(v, o);
                if (threadIdx.x < 4)
#pragma unroll
                    for (int j = 0; j < NC; ++j) sh[((g*nw + threadIdx.y)*NC + j)*FSTEP + i + threadIdx.x] = o[j];
            }
            p += fb; if constexpr (FUSE) pg += fb;
        }
        __syncthreads();
        if (c < FSTEP) {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                float s = 0.0f, a = 0.0f;
                for (int w = 0; w < nw; ++w) { s += sh[(w*NC + j)*FSTEP + c]; if constexpr (FUSE) a += sh[((nw + w)*NC + j)*FSTEP + c]; }
                if constexpr (FUSE) {
                    if (side) { side[r0 + r + c] = a; side[19968 + r0 + r + c] = s; }
                    if constexpr (PK) {
                        const int j_ = r0 + r + c; const float2 k_ = pk->cst[j_]; const float g_ = 1.0f/(1.0f + expf(-a)), d_ = (g_ + a*g_*(1.0f - g_))*s, h_ = a*g_, e_ = d_*d_*k_.x + h_*h_*k_.y; const int l_ = threadIdx.x, q_ = e_ >= 4.0f*pk->tau ? 0 : e_ >= pk->tau ? 1 : 2;
                        const uint2 o_ = make_uint2(pk->inv[j_], (uint32_t) __half_as_ushort(__float2half(a)) | (uint32_t) __half_as_ushort(__float2half(s)) << 16);
#pragma unroll
                        for (int i = 0; i < 2; ++i) { const uint32_t m = __ballot_sync(0xffffffffu, q_ == i); if (q_ == i) ls[i][threadIdx.y & 1][ln[i] + __popc(m & ((1u << l_) - 1))] = o_; ln[i] += __popc(m); }
                    }
                    switch (glu) {
                        case GGML_GLU_OP_SWIGLU: s *= ggml_cuda_op_silu_single(a); break;
                        case GGML_GLU_OP_GEGLU:  s *= ggml_cuda_op_gelu_single(a); break;
                        default:                 s *= a; break;
                    }
                }
                dst[j*sd + r0 + r + c] = s;
            }
        }
        __syncthreads();
    }
    if constexpr (PK) {
        if (c < FSTEP && !threadIdx.x) { lc[0][threadIdx.y] = ln[0]; lc[1][threadIdx.y] = ln[1]; } __syncthreads();
        const int a0 = lc[0][0], a1 = a0 + lc[0][1], a2 = a1 + lc[1][0], n = a2 + lc[1][1]; const uint32_t at = (uint32_t) blockIdx.x*pk->cap; uint2 * o = pk->list + at;
        for (int e = c; e < n; e += 32*nw) o[e] = e < a0 ? ls[0][0][e] : e < a1 ? ls[0][1][e - a0] : e < a2 ? ls[1][0][e - a1] : ls[1][1][e - a2];
        __threadfence_system(); __syncthreads(); if (!c) { *(uint4 *) (pk->tab + blockIdx.x) = make_uint4(at, (uint32_t) n | (uint32_t) a1 << 16, *pk->st + 1, gridDim.x); __threadfence_system(); }
    }
}
#define FMV(name, F, NC, FUSE, RB, REG) \
extern "C" __global__ __maxnreg__(REG) void name(const uint8_t * x, const uint8_t * gate, const block_q8_1 * y, float * dst, int bpr, int nch, int sy, int sd, int glu, float * side) { fmv<F, NC, FUSE, RB>(x, gate, y, dst, bpr, nch, sy, sd, glu, FUSE ? side : nullptr); }
#define FMVP(name, F, REG) \
extern "C" __global__ __maxnreg__(REG) void name(const uint8_t * x, const uint8_t * gate, const block_q8_1 * y, float * dst, int bpr, int nch, int sy, int sd, int glu, const fn_pk pk) { fmv<F, 1, true, 256, true>(x, gate, y, dst, bpr, nch, sy, sd, glu, nullptr, &pk); }
