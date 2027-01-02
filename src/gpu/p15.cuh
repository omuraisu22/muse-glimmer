// 自作の形式 その3: 1個 1.5bit の符号 (8段)。2行で1組 (偶数行 1ビット、奇数行 2ビット)。256行が1本の並びで、段は、自分のビットと前の行のビットの XOR だけで決まる
//  入れ物は、256個ごとに 50バイト (1枚: IQ1_S と同じ大きさ) か 98バイト (2枚重ね: IQ3_XXS と同じ大きさ)
//  4行ずつまとめて置く: [256個ごとに、4行ぶんの倍率 16bit × 4][語の面 0][面 1][面 2]。面は、1枚なら 64bit、2枚なら 128bit を、32個ごとに並べたもの
//    1枚: (A0 B0)(C0 A1)(B1 C1)   2枚: (A0 B0 C0 a0)(b0 c0 A1 B1)(C1 a1 b1 c1)。大文字は1枚目、小文字は2枚目、0 と 1 は行の組
//  倍率: 1枚なら 16bit の小数。2枚なら、2つの倍率を 16bit に詰めてある: 上の9bit = 1枚目 2^(-7.5 - a*12.5/512)、下の7bit = 2枚目は1枚目の 2^(-b/32) 倍
//  j ビット目の列は tr3 と同じ
#pragma once
#define P15_FN static __device__ __forceinline__
P15_FN uint32_t p15_perm(uint32_t x, uint32_t y, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(s)); return r; }
P15_FN int p15_dp(uint32_t a, int b, int c) { int r; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
P15_FN uint32_t p15_x3(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
P15_FN uint32_t p15_sel(uint32_t a, uint32_t b, uint32_t m) { return (a & m) | (b & ~m); }
P15_FN float p15_exp2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
P15_FN void p15_scale2(uint32_t v, float & a, float & b) { a = p15_exp2(-7.5f - (float) (v >> 7)*(12.5f/512.0f)); b = a*p15_exp2((float) (v & 127)*(-1.0f/32.0f)); }
struct p15_hist { uint32_t a[2], b[3], c[3]; };  // 前の組のビット ([0] が1つ前)

// 段の番号の3つの面 → 4ビットずつ 32個。n[k] の t 番目は、列 4*(2k + (t>>2)) + (t&3)
P15_FN void p15_nib(uint32_t p0, uint32_t p1, uint32_t p2, uint32_t (&n)[4]) {
    const uint32_t c0 = p15_sel(p0, p1 << 1, 0x55555555u), c1 = p15_sel(p0 >> 1, p1, 0x55555555u), d0 = p2 & 0x55555555u, d1 = (p2 >> 1) & 0x55555555u;
    n[0] = p15_sel(c0, d0 << 2, 0x33333333u); n[1] = p15_sel(c1, d1 << 2, 0x33333333u); n[2] = p15_sel(c0 >> 2, d0, 0x33333333u); n[3] = p15_sel(c1 >> 2, d1, 0x33333333u);
}
template <uint32_t LO, uint32_t HI, int NC>
P15_FN void p15_dot(const uint32_t (&n)[4], const int (&u)[NC][8], int (&s)[NC]) {
#pragma unroll
    for (int j = 0; j < NC; ++j) s[j] = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t v0 = p15_perm(LO, HI, n[k]), v1 = p15_perm(LO, HI, n[k] >> 16);
#pragma unroll
        for (int j = 0; j < NC; ++j) { s[j] = p15_dp(v0, u[j][2*k], s[j]); s[j] = p15_dp(v1, u[j][2*k + 1], s[j]); }
    }
}
// 1組 (2行) ぶん。単位は 1/75 (偶数行 1/74.98、奇数行 1/74.81)。倍率のほうで合わせてある
template <int NC>
P15_FN void p15_pair(uint32_t A, uint32_t B, uint32_t C, p15_hist & h, const int (&u)[NC][8], int (&s0)[NC], int (&s1)[NC]) {
    uint32_t n[4];
    p15_nib(p15_x3(p15_x3(h.b[0], h.c[0], h.c[1]), h.a[1], h.b[2]), p15_x3(h.c[0], h.b[1], h.a[1]), p15_x3(A, h.c[0], h.a[0]) ^ p15_x3(h.b[1], h.c[1], h.c[2]), n);
    p15_dot<0xefdbbf82u, 0x7e412511u, NC>(n, u, s0);
    const uint32_t q = p15_x3(h.a[0], h.b[1], h.b[2]);
    p15_nib(h.c[0] ^ h.c[1], p15_x3(B, A, q), p15_x3(C, h.a[1], q), n);
    p15_dot<0xf8d8bd81u, 0x7f432808u, NC>(n, u, s1);
    h.a[1] = h.a[0]; h.a[0] = A; h.b[2] = h.b[1]; h.b[1] = h.b[0]; h.b[0] = B; h.c[2] = h.c[1]; h.c[1] = h.c[0]; h.c[0] = C;
}
