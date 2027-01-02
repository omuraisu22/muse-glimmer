// 自作の形式 その3 (p15.cuh) の掛け算。スレッド1本が、入力32個をレジスタに持ったまま、256行を上から順に計算する (tr3_fast.cu と同じやり方)
#include "src/common-arch.cuh"
#include "src/common-context.cuh"
#include "src/common-math.cuh"
#include "src/unary.cuh"
#include "src/vecdotq.cuh"
#include "src/mm.cuh"
#include "p15.cuh"

// r: この4行の先頭。ST: 重ねる枚数
template <int NC, int ST>
static __device__ __forceinline__ void p15_four(const uint8_t * r, const int bpr, const int nch, const int c, const bool live, p15_hist (&h)[ST], const int (&u)[NC][8], const float (&ds)[NC], float (&out)[NC]) {
    float v[NC][4];
#pragma unroll
    for (int j = 0; j < NC; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) v[j][i] = 0.0f;
    if (live) {
        const uint2 d = ((const uint2 *) r)[c >> 3]; const uint32_t dd[4] = { d.x & 0xffffu, d.x >> 16, d.y & 0xffffu, d.y >> 16 };
        if constexpr (ST == 1) {
            const uint2 * q = (const uint2 *) (r + 8*bpr) + c; const uint2 w0 = q[0], w1 = q[nch], w2 = q[2*nch]; int s[4][NC];
            p15_pair<NC>(w0.x, w0.y, w1.x, h[0], u, s[0], s[1]); p15_pair<NC>(w1.y, w2.x, w2.y, h[0], u, s[2], s[3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) { half e; *(uint16_t *) &e = (uint16_t) dd[i]; const float a = __half2float(e);
#pragma unroll
                for (int j = 0; j < NC; ++j) v[j][i] = (float) s[i][j]*(a*ds[j]); }
        } else {
            const uint4 * q = (const uint4 *) (r + 8*bpr) + c; const uint4 w0 = q[0], w1 = q[nch], w2 = q[2*nch]; int s[4][NC], t[4][NC];
            p15_pair<NC>(w0.x, w0.y, w0.z, h[0], u, s[0], s[1]); p15_pair<NC>(w0.w, w1.x, w1.y, h[1], u, t[0], t[1]);
            p15_pair<NC>(w1.z, w1.w, w2.x, h[0], u, s[2], s[3]); p15_pair<NC>(w2.y, w2.z, w2.w, h[1], u, t[2], t[3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) { float a, b; p15_scale2(dd[i], a, b);
#pragma unroll
                for (int j = 0; j < NC; ++j) v[j][i] = ((float) s[i][j]*a + (float) t[i][j]*b)*ds[j]; }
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

#define P15_STEP 64
template <int NC, int ST, bool FUSE>
static __device__ __forceinline__ void p15_mv(const uint8_t * __restrict__ x, const uint8_t * __restrict__ gate, const block_q8_1 * __restrict__ y, float * __restrict__ dst,
                                             const int bpr, const int nch, const int sy, const int sd, const int glu) {
    extern __shared__ float sh[];
    const int nw = blockDim.y, c = 32*threadIdx.y + threadIdx.x, r0 = 256*blockIdx.x, fb = 4*bpr*(ST == 1 ? 50 : 98); const bool live = c < nch; const int cc = live ? c : 0;
    int u[NC][8]; float ds[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const block_q8_1 * q = y + j*sy + cc;
#pragma unroll
        for (int i = 0; i < 8; ++i) u[j][i] = get_int_b4(q->qs, i);
        ds[j] = live ? __low2float(q->ds) : 0.0f;
    }
    p15_hist h[ST] = {}, k[ST] = {};
    const uint8_t * p = x + (size_t) (r0/4)*fb, * pg = gate + (FUSE ? (size_t) (r0/4)*fb : 0);
    for (int r = 0; r < 256; r += P15_STEP) {
        for (int i = 0; i < P15_STEP; i += 4) {
            float o[NC];
            p15_four<NC, ST>(p, bpr, nch, cc, live, h, u, ds, o); p += fb;
            if (threadIdx.x < 4)
#pragma unroll
                for (int j = 0; j < NC; ++j) sh[(threadIdx.y*NC + j)*P15_STEP + i + threadIdx.x] = o[j];
            if constexpr (FUSE) {
                p15_four<NC, ST>(pg, bpr, nch, cc, live, k, u, ds, o); pg += fb;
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
                dst[j*sd + r0 + r + c] = s;
            }
        }
        __syncthreads();
    }
}
#define P15_KERNEL(name, NC, ST, FUSE) \
extern "C" __global__ void name(const uint8_t * x, const uint8_t * gate, const block_q8_1 * y, float * dst, int bpr, int nch, int sy, int sd, int glu) { p15_mv<NC, ST, FUSE>(x, gate, y, dst, bpr, nch, sy, sd, glu); }
P15_KERNEL(p15_mv1g, 1, 1, true)
P15_KERNEL(p30_mv1g, 1, 2, true)
P15_KERNEL(p15_mv1, 1, 1, false)
P15_KERNEL(p15_mv2, 2, 1, false)
P15_KERNEL(p15_mv3, 3, 1, false)
P15_KERNEL(p15_mv4, 4, 1, false)
P15_KERNEL(p15_mv5, 5, 1, false)
P15_KERNEL(p15_mv6, 6, 1, false)
P15_KERNEL(p15_mv7, 7, 1, false)
P15_KERNEL(p15_mv8, 8, 1, false)
P15_KERNEL(p30_mv1, 1, 2, false)
P15_KERNEL(p30_mv2, 2, 2, false)
P15_KERNEL(p30_mv3, 3, 2, false)
P15_KERNEL(p30_mv4, 4, 2, false)
P15_KERNEL(p30_mv5, 5, 2, false)
P15_KERNEL(p30_mv6, 6, 2, false)
P15_KERNEL(p30_mv7, 7, 2, false)
P15_KERNEL(p30_mv8, 8, 2, false)
