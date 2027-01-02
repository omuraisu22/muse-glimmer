// 自作の形式 その3 (p15.cuh) の掛け算。スレッド1本が、入力32個をレジスタに持ったまま、256行を上から順に計算する (tr3_fast.cu と同じやり方)
#include "src/common-arch.cuh"
#include "src/common-context.cuh"
#include "src/common-math.cuh"
#include "src/unary.cuh"
#include "src/vecdotq.cuh"
#include "src/mm.cuh"
#include "p15.cuh"

// 重みの並び: 列の組 (256列) のうち、はじめの lo 個は1枚、残りは2枚重ね。lo = bpr なら全部1枚、lo = 0 なら全部2枚
struct p15_mat { const uint8_t * p; int pair, words; bool two; };  // この組 (256行) の先頭、2行ぶんのバイト数、自分の語の場所、2枚重ねか

template <int NC>
static __device__ __forceinline__ void p15_four(const p15_mat & m, const int bpr, const int c, const bool live, p15_hist & h, p15_hist & g, int i2, const int (&u)[NC][8], const float (&ds)[NC], float (&out)[NC]) {
    float v[NC][4];
#pragma unroll
    for (int j = 0; j < NC; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) v[j][i] = 0.0f;
    if (live) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint8_t * r = m.p + (size_t) (i2 + i)*m.pair; const uint32_t * w = (const uint32_t *) (r + m.words); const uint16_t * d = (const uint16_t *) r + (c >> 3);
            int s0[NC], s1[NC]; p15_pair<NC>(w[0], w[1], w[2], h, u, s0, s1);
            if (m.two) {
                int t0[NC], t1[NC]; float a0, b0, a1, b1; p15_scale2(d[0], a0, b0); p15_scale2(d[bpr], a1, b1); p15_pair<NC>(w[3], w[4], w[5], g, u, t0, t1);
#pragma unroll
                for (int j = 0; j < NC; ++j) { v[j][2*i] = ((float) s0[j]*a0 + (float) t0[j]*b0)*ds[j]; v[j][2*i + 1] = ((float) s1[j]*a1 + (float) t1[j]*b1)*ds[j]; }
            } else {
                half e0, e1; *(uint16_t *) &e0 = d[0]; *(uint16_t *) &e1 = d[bpr]; const float a0 = __half2float(e0), a1 = __half2float(e1);
#pragma unroll
                for (int j = 0; j < NC; ++j) { v[j][2*i] = (float) s0[j]*a0*ds[j]; v[j][2*i + 1] = (float) s1[j]*a1*ds[j]; }
            }
        }
    }
    const bool o1 = threadIdx.x & 1, o2 = threadIdx.x & 2;
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float e = o1 ? v[j][1] : v[j][0], f = o1 ? v[j][3] : v[j][2];
        e += __shfl_xor_sync(0xffffffffu, o1 ? v[j][0] : v[j][1], 1); f += __shfl_xor_sync(0xffffffffu, o1 ? v[j][2] : v[j][3], 1);
        float q = o2 ? f : e; q += __shfl_xor_sync(0xffffffffu, o2 ? e : f, 2);
        q += __shfl_xor_sync(0xffffffffu, q, 4); q += __shfl_xor_sync(0xffffffffu, q, 8); q += __shfl_xor_sync(0xffffffffu, q, 16);
        out[j] = q;
    }
}

// 行の組 (256行) のうち、はじめの rlo 組は1枚、残りは2枚重ね。列の組は、はじめの clo 組が1枚
static __device__ __forceinline__ p15_mat p15_at(const uint8_t * x, const int g, const int bpr, const int c, const int rlo, const int clo) {
    p15_mat m; const int cb = c >> 3; const bool rows = rlo >= 0;  // rows: 行で分ける形
    if (rows) {
        m.two = g >= rlo; m.pair = 2*bpr*(m.two ? 98 : 50); m.words = 4*bpr + c*(m.two ? 24 : 12);
        m.p = x + (size_t) 256*bpr*((size_t) min(g, rlo)*50 + (size_t) max(g - rlo, 0)*98);
    } else {
        m.two = cb >= clo; m.pair = 2*(clo*50 + (bpr - clo)*98); m.words = 4*bpr + (m.two ? clo*96 + (c - clo*8)*24 : c*12);
        m.p = x + (size_t) 128*g*m.pair;
    }
    return m;
}

#define P15_STEP 64
template <int NC, bool FUSE>
static __device__ __forceinline__ void p15_mv(const uint8_t * __restrict__ x, const uint8_t * __restrict__ gate, const block_q8_1 * __restrict__ y, float * __restrict__ dst,
                                             const int bpr, const int nch, const int sy, const int sd, const int glu, const int rlo, const int clo, const int grlo) {
    extern __shared__ float sh[];
    const int nw = blockDim.y, c = 32*threadIdx.y + threadIdx.x, g = blockIdx.x; const bool live = c < nch; const int cc = live ? c : 0;
    int u[NC][8]; float ds[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const block_q8_1 * q = y + j*sy + cc;
#pragma unroll
        for (int i = 0; i < 8; ++i) u[j][i] = get_int_b4(q->qs, i);
        ds[j] = live ? __low2float(q->ds) : 0.0f;
    }
    p15_hist h = {}, h2 = {}, k = {}, k2 = {};
    const p15_mat m = p15_at(x, g, bpr, cc, rlo, clo), mg = FUSE ? p15_at(gate, g, bpr, cc, grlo, clo) : m;
    for (int r = 0; r < 256; r += P15_STEP) {
        for (int i = 0; i < P15_STEP; i += 4) {
            float o[NC];
            p15_four<NC>(m, bpr, cc, live, h, h2, (r + i)/2, u, ds, o);
            if (threadIdx.x < 4)
#pragma unroll
                for (int j = 0; j < NC; ++j) sh[(threadIdx.y*NC + j)*P15_STEP + i + threadIdx.x] = o[j];
            if constexpr (FUSE) {
                p15_four<NC>(mg, bpr, cc, live, k, k2, (r + i)/2, u, ds, o);
                if (threadIdx.x < 4)
#pragma unroll
                    for (int j = 0; j < NC; ++j) sh[((nw + threadIdx.y)*NC + j)*P15_STEP + i + threadIdx.x] = o[j];
            }
        }
        __syncthreads();
        if (c < P15_STEP) {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                float s = 0.0f, a = 0.0f;
                for (int w = 0; w < nw; ++w) { s += sh[(w*NC + j)*P15_STEP + c]; if constexpr (FUSE) a += sh[((nw + w)*NC + j)*P15_STEP + c]; }
                if constexpr (FUSE) {
                    switch (glu) {
                        case GGML_GLU_OP_SWIGLU: s *= ggml_cuda_op_silu_single(a); break;
                        case GGML_GLU_OP_GEGLU:  s *= ggml_cuda_op_gelu_single(a); break;
                        default:                 s *= a; break;
                    }
                }
                dst[j*sd + 256*g + r + c] = s;
            }
        }
        __syncthreads();
    }
}
#define P15_KERNEL(name, NC, FUSE) \
extern "C" __global__ void name(const uint8_t * x, const uint8_t * gate, const block_q8_1 * y, float * dst, int bpr, int nch, int sy, int sd, int glu, int rlo, int clo, int grlo) { \
    p15_mv<NC, FUSE>(x, gate, y, dst, bpr, nch, sy, sd, glu, rlo, clo, grlo); }
P15_KERNEL(p15_mv1, 1, false)
P15_KERNEL(p15_mv1g, 1, true)
P15_KERNEL(p15_mv2, 2, false)
P15_KERNEL(p15_mv3, 3, false)
P15_KERNEL(p15_mv4, 4, false)
P15_KERNEL(p15_mv5, 5, false)
P15_KERNEL(p15_mv6, 6, false)
P15_KERNEL(p15_mv7, 7, false)
P15_KERNEL(p15_mv8, 8, false)
