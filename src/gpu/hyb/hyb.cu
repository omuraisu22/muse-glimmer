// GPU と CPU に同時に計算させるときの、受け渡しの遅れを測るための小さな計算
#include <cstdint>
// VRAM から mb ぶん読むだけ (重みの掛け算のかわり)
extern "C" __global__ void busy(const uint4 * p, int n, float * out) {  // n: 1つのまとまりが読む 16バイトの数 (スレッドあたり)
    uint4 s = make_uint4(0, 0, 0, 0); const int t = threadIdx.x + blockDim.x*blockIdx.x, w = blockDim.x*gridDim.x;
    for (int i = 0; i < n; i += 4) { const uint4 a = p[(size_t) i*w + t], b = p[(size_t) (i + 1)*w + t], c = p[(size_t) (i + 2)*w + t], d = p[(size_t) (i + 3)*w + t]; s.x ^= a.x ^ b.y ^ c.z ^ d.w; s.y += a.y + b.z + c.w + d.x; }
    if ((s.x ^ s.y) == 0x12345678u) out[0] = 1.0f;
}
extern "C" __global__ void tiny(float * x, int n) { const int i = threadIdx.x + blockDim.x*blockIdx.x; if (i < n) x[i] = x[i]*0.5f + 1.0f; }  // 正規化などの小さな計算のかわり
// 入力 y を、CPU から見えるメモリに書いて、印をつける
extern "C" __global__ void tap(const float * y, float * host, volatile uint32_t * flag, uint32_t seq, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) host[i] = y[i];
    __threadfence_system(); __syncthreads();
    if (!threadIdx.x) { *flag = seq; __threadfence_system(); }
}
extern "C" __global__ void mark(volatile uint32_t * flag, uint32_t seq) { *flag = seq; __threadfence_system(); }
extern "C" __global__ void addh(float * out, const float * host, int n) { const int i = threadIdx.x + blockDim.x*blockIdx.x; if (i < n) out[i] += host[i]; }

// CPU の答えの印を GPU の中で待ってから、足す
extern "C" __global__ void waitadd(float * out, const float * host, const volatile uint32_t * flag, uint32_t seq, int n) {
    if (!threadIdx.x) { while ((int32_t) (*flag - seq) < 0) { __nanosleep(200); } __threadfence_system(); }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] += host[i];
}
