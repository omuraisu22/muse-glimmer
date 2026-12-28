// 自作の形式を速く計算する: スレッド1本が、入力32個をレジスタに持ったまま、256行を上から順に計算する。
// 行ごとに読むのは重み (8バイト) と倍率だけ。前の4行のビットもレジスタに残っているので、読み直さない
#include "src/common-arch.cuh"
#include "src/common-context.cuh"
#include "src/common-math.cuh"
#include "src/unary.cuh"
#include "src/vecdotq.cuh"
#include "src/mm.cuh"

struct tr3_hist { uint32_t a[4], b[4]; };  // [0] が4行前、[3] が1行前

template <int NC>
static __device__ __forceinline__ void tr3_row(const uint32_t a0, const uint32_t b0, const uint32_t a1, const uint32_t a3, const uint32_t a4, const uint32_t b2, const uint32_t b4,
                                              const int (&u)[NC][8], int (&s)[NC]) {
    const tr3_nib q = tr3_decode(a0, b0, a1, a3, a4, b2, b4);
    int p[NC] = {0}, m[NC] = {0};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t v = q.n[k], w = v ^ 0x88888888u, vh = v >> 16, wh = w >> 16;
        const uint32_t p0 = tr3_perm(TR3_MAG_LO, TR3_MAG_HI, w), p1 = tr3_perm(TR3_MAG_LO, TR3_MAG_HI, wh);
        const uint32_t m0 = tr3_perm(TR3_MAG_LO, TR3_MAG_HI, v), m1 = tr3_perm(TR3_MAG_LO, TR3_MAG_HI, vh);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            p[j] = ggml_cuda_dp4a(p0, u[j][2*k], p[j]);     m[j] = ggml_cuda_dp4a(m0, u[j][2*k], m[j]);
            p[j] = ggml_cuda_dp4a(p1, u[j][2*k + 1], p[j]); m[j] = ggml_cuda_dp4a(m1, u[j][2*k + 1], m[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) s[j] = p[j] - m[j];
}

// 4行ぶんを読んで計算し、32本のスレッドの合計を v に入れる (lane 0〜3 が、その4行)
template <int NC>
static __device__ __forceinline__ void tr3_four(const uint8_t * p, const int rb, const int bpr, const int c, const bool live, tr3_hist & h,
                                               const int (&u)[NC][8], const float (&ds)[NC], float (&out)[NC]) {
    uint32_t a[8], b[8];
    float d[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { a[i] = h.a[i]; b[i] = h.b[i]; a[4 + i] = 0; b[4 + i] = 0; d[i] = 0.0f; }
    float v[NC][4];
    if (live) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t * r = p + i*rb; const uint32_t * w = (const uint32_t *) (r + 2*bpr) + 2*c;
            a[4 + i] = w[0]; b[4 + i] = w[1]; d[i] = __half2float(*((const half *) r + (c >> 3)));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int s[NC];
            tr3_row<NC>(a[4 + i], b[4 + i], a[3 + i], a[1 + i], a[i], b[2 + i], b[i], u, s);
#pragma unroll
            for (int j = 0; j < NC; ++j) v[j][i] = (float) s[j]*d[i]*ds[j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < NC; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) v[j][i] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) { h.a[i] = a[4 + i]; h.b[i] = b[4 + i]; }
    const bool o1 = threadIdx.x & 1, o2 = threadIdx.x & 2;
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float e = (o1 ? v[j][1] : v[j][0]) , f = (o1 ? v[j][3] : v[j][2]);
        e += __shfl_xor_sync(0xffffffffu, o1 ? v[j][0] : v[j][1], 1);
        f += __shfl_xor_sync(0xffffffffu, o1 ? v[j][2] : v[j][3], 1);
        float g = o2 ? f : e;
        g += __shfl_xor_sync(0xffffffffu, o2 ? e : f, 2);
        g += __shfl_xor_sync(0xffffffffu, g, 4);
        g += __shfl_xor_sync(0xffffffffu, g, 8);
        g += __shfl_xor_sync(0xffffffffu, g, 16);
        out[j] = g;
    }
}

#define TR3_STEP 64  // この行数ごとに、ワープの合計を足し合わせて書き出す

// x: 重み (up)、gate: いっしょに計算するゲート (なければ 0)。bpr: 1行の256個の数、nch: 1行の32個の数
template <int NC, bool FUSE>
static __device__ __forceinline__ void tr3_mv(const uint8_t * __restrict__ x, const uint8_t * __restrict__ gate, const block_q8_1 * __restrict__ y, float * __restrict__ dst,
                                             const int bpr, const int nch, const int stride_col_y, const int stride_col_dst, const int glu) {
    extern __shared__ float sh[];  // [組][ワープ][語][行]
    const int nw = blockDim.y, c = 32*threadIdx.y + threadIdx.x, r0 = 256*blockIdx.x, rb = 66*bpr;
    const bool live = c < nch;
    int u[NC][8]; float ds[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const block_q8_1 * q = y + j*stride_col_y + (live ? c : 0);
#pragma unroll
        for (int i = 0; i < 8; ++i) u[j][i] = get_int_b4(q->qs, i);
        ds[j] = live ? __low2float(q->ds) : 0.0f;
    }
    tr3_hist h = {}, hg = {};
    const uint8_t * p = x + (size_t) r0*rb, * pg = gate + (FUSE ? (size_t) r0*rb : 0);
    for (int r = 0; r < 256; r += TR3_STEP) {
        for (int i = 0; i < TR3_STEP; i += 4) {
            float o[NC], og[NC];
            tr3_four<NC>(p, rb, bpr, c, live, h, u, ds, o);
            if (threadIdx.x < 4)
#pragma unroll
                for (int j = 0; j < NC; ++j) sh[(threadIdx.y*NC + j)*TR3_STEP + i + threadIdx.x] = o[j];
            p += 4*rb;
            if constexpr (FUSE) {
                tr3_four<NC>(pg, rb, bpr, c, live, hg, u, ds, og);
                if (threadIdx.x < 4)
#pragma unroll
                    for (int j = 0; j < NC; ++j) sh[((nw + threadIdx.y)*NC + j)*TR3_STEP + i + threadIdx.x] = og[j];
                pg += 4*rb;
            }
        }
        __syncthreads();
        if (c < TR3_STEP) {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                float s = 0.0f, g = 0.0f;
                for (int k = 0; k < nw; ++k) { s += sh[(k*NC + j)*TR3_STEP + c]; if constexpr (FUSE) g += sh[((nw + k)*NC + j)*TR3_STEP + c]; }
                if constexpr (FUSE) {
                    switch (glu) {
                        case GGML_GLU_OP_SWIGLU: s *= ggml_cuda_op_silu_single(g); break;
                        case GGML_GLU_OP_GEGLU:  s *= ggml_cuda_op_gelu_single(g); break;
                        default:                 s *= g; break;
                    }
                }
                dst[j*stride_col_dst + r0 + r + c] = s;
            }
        }
        __syncthreads();
    }
}

#define TR3_KERNEL(name, NC, FUSE) \
extern "C" __global__ void name(const uint8_t * x, const uint8_t * gate, const block_q8_1 * y, float * dst, int bpr, int nch, int stride_col_y, int stride_col_dst, int glu) { \
    tr3_mv<NC, FUSE>(x, gate, y, dst, bpr, nch, stride_col_y, stride_col_dst, glu); }
TR3_KERNEL(tr3_mv1, 1, false)
TR3_KERNEL(tr3_mv1g, 1, true)
TR3_KERNEL(tr3_mv2, 2, false)
TR3_KERNEL(tr3_mv3, 3, false)
TR3_KERNEL(tr3_mv4, 4, false)
TR3_KERNEL(tr3_mv5, 5, false)
TR3_KERNEL(tr3_mv6, 6, false)
TR3_KERNEL(tr3_mv7, 7, false)
TR3_KERNEL(tr3_mv8, 8, false)
