#pragma once
// 自作の形式 その2。入れ物は IQ2_XXS と同じ大きさ (256個で66バイト)
//  1行 = [256個ごとの倍率 (16bitの小数) × bpr] + [32個ごとに A (32bit), B (32bit)]。bpr = 1行の256個の数
//  256行を1本の並びとして、段は、自分の2ビットと、前の4行の2ビットから決まる (はじめの4行は、前を0とみなす)
//  j ビット目の列 = 4*(2*(j&3) + (j>>4)) + ((j>>2)&3)
#ifdef __CUDACC__
#define TR3_FN static __device__ __forceinline__
TR3_FN uint32_t tr3_perm(uint32_t x, uint32_t y, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(s)); return r; }
#else
#define TR3_FN static inline
static inline uint32_t tr3_perm(uint32_t x, uint32_t y, uint32_t s) {  // 作業場での確かめ用: GPU の prmt と同じ動き
    const uint64_t v = (uint64_t) y << 32 | x; uint32_t r = 0;
    for (int i = 0; i < 4; i++) { const uint32_t c = s >> 4*i & 15, b = v >> 8*(c & 7) & 255; r |= (c & 8 ? (b & 128 ? 255u : 0u) : b) << 8*i; }
    return r;
}
#endif
#ifndef TR3_MAG_LO
#error "TR3_MAG_LO / TR3_MAG_HI (8段の大きさ) が必要"
#endif
struct tr3_nib { uint32_t n[4]; };  // n[r] の t 番目の4ビット = [符号 (1なら正), 大きさの番号 3ビット]、列は 4*(2r + (t>>2)) + (t&3)

// 前の行のビットから、32個ぶんの段の番号を一度に作って並べかえる
TR3_FN tr3_nib tr3_decode(uint32_t a0, uint32_t b0, uint32_t a1, uint32_t a3, uint32_t a4, uint32_t b2, uint32_t b4) {
    const uint32_t t0 = b0 ^ a1;
    const uint32_t p3 = t0 ^ a4;           // 符号
    const uint32_t p0 = ~(b2 ^ t0);
    const uint32_t p1 = ~(a3 ^ b0 ^ a4);
    const uint32_t p2 = ~(a0 ^ b4 ^ t0);
    const uint32_t c0 = (p0 & 0x55555555u) | ((p1 << 1) & 0xaaaaaaaau), c1 = ((p0 >> 1) & 0x55555555u) | (p1 & 0xaaaaaaaau);
    const uint32_t d0 = (p2 & 0x55555555u) | ((p3 << 1) & 0xaaaaaaaau), d1 = ((p2 >> 1) & 0x55555555u) | (p3 & 0xaaaaaaaau);
    tr3_nib o;
    o.n[0] = (c0 & 0x33333333u) | ((d0 << 2) & 0xccccccccu);
    o.n[1] = (c1 & 0x33333333u) | ((d1 << 2) & 0xccccccccu);
    o.n[2] = ((c0 >> 2) & 0x33333333u) | (d0 & 0xccccccccu);
    o.n[3] = ((c1 >> 2) & 0x33333333u) | (d1 & 0xccccccccu);
    return o;
}
// 4ビット4つ (下16ビット) → 正の側だけの大きさ / 負の側だけの大きさ (反対側は0)
TR3_FN uint32_t tr3_pos(uint32_t n) { return tr3_perm(TR3_MAG_LO, TR3_MAG_HI, n ^ 0x8888u); }
TR3_FN uint32_t tr3_neg(uint32_t n) { return tr3_perm(TR3_MAG_LO, TR3_MAG_HI, n); }
// 4ビット4つ → 符号つきの値4つ
TR3_FN uint32_t tr3_val(uint32_t n) {
    uint32_t s = (n >> 3) & 0x1111u; s = (s & 0x0011u) | ((s & 0x1100u) << 8); s = (s & 0x00010001u) | ((s & 0x00100010u) << 4);
    const uint32_t m = (s ^ 0x01010101u) * 0xffu;  // 負なら 0xff
    return (tr3_perm(TR3_MAG_LO, TR3_MAG_HI, n & 0x7777u) ^ m) + (m & 0x01010101u);  // 大きさに 0 はないので、くり上がりは起きない
}
// どの行でも単独で読めるもの (前の4行も読む)。row: 行、c: 32個のかたまりの番号
TR3_FN tr3_nib tr3_read(const void * x, int row, int bpr, int c, float * d) {
    const int rb = bpr*66; const uint8_t * p = (const uint8_t *) x + (size_t) row*rb;
    const uint32_t * w = (const uint32_t *) (p + 2*bpr + 8*c); const int r = row & 255;
#ifdef __CUDACC__
    *d = __half2float(*(const half *) (p + 2*(c >> 3)));
#else
    *d = 1;
#endif
#define TR3_W(k, i) (r >= (k) ? *(const uint32_t *) ((const uint8_t *) (w + (i)) - (size_t) (k)*rb) : 0u)
    return tr3_decode(w[0], w[1], TR3_W(1, 0), TR3_W(3, 0), TR3_W(4, 0), TR3_W(2, 1), TR3_W(4, 1));
}
