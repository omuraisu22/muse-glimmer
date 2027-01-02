// 自作の形式 その3: 1個 1.5bit の符号 (8段)。2行で1組 (偶数行 1ビット、奇数行 2ビット)。256行が1本の並びで、段は、自分のビットと前の行のビットの XOR だけで決まる
//  入れ物は、256個ごとに 50バイト (1枚: IQ1_S と同じ大きさ) か 98バイト (2枚重ね: IQ3_XXS と同じ大きさ)
//  4行ずつまとめて置く: [256個ごとに、4行ぶんの倍率 16bit × 4][語の面 0][面 1][面 2]。面は、1枚なら 64bit、2枚なら 128bit を、32個ごとに並べたもの
//    1枚: (A0 B0)(C0 A1)(B1 C1)   2枚: (A0 B0 C0 a0)(b0 c0 A1 B1)(C1 a1 b1 c1)。大文字は1枚目、小文字は2枚目、0 と 1 は行の組
//  倍率: 1枚なら 16bit の小数。2枚なら、2つの倍率を 16bit に詰めてある: 上の9bit = 1枚目 2^(-7.5 - a*12.5/512)、下の7bit = 2枚目は1枚目の 2^(-b/32) 倍
//  j ビット目の列は tr3 と同じ
#pragma once
#ifdef __CUDACC__
#define P15_FN static __device__ __forceinline__
P15_FN uint32_t p15_perm(uint32_t x, uint32_t y, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(s)); return r; }
P15_FN int p15_dp(uint32_t a, int b, int c) { int r; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
P15_FN uint32_t p15_x3(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
P15_FN float p15_exp2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
#else  // 作業場での確かめ用: GPU と同じ動き
#define P15_FN static inline
P15_FN uint32_t p15_perm(uint32_t x, uint32_t y, uint32_t s) { const uint64_t v = (uint64_t) y << 32 | x; uint32_t r = 0; for (int i = 0; i < 4; i++) { const uint32_t c = s >> 4*i & 15, b = v >> 8*(c & 7) & 255; r |= (c & 8 ? (b & 128 ? 255u : 0u) : b) << 8*i; } return r; }
P15_FN int p15_dp(uint32_t a, int b, int c) { for (int i = 0; i < 4; i++) c += (int) (int8_t) (a >> 8*i)*(int) (int8_t) ((uint32_t) b >> 8*i); return c; }
P15_FN uint32_t p15_x3(uint32_t a, uint32_t b, uint32_t c) { return a ^ b ^ c; }
P15_FN float p15_exp2(float x) { return exp2f(x); }
#endif
#ifdef __CUDACC__
template <uint32_t M> P15_FN uint32_t p15_sel(uint32_t a, uint32_t b) { uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xe4;" : "=r"(r) : "r"(a), "r"(b), "n"(M)); return r; }  // M のビットは a、ほかは b
P15_FN uint32_t p15_even(uint32_t a) { uint32_t r; asm("and.b32 %0, %1, 0x55555555;" : "=r"(r) : "r"(a)); return r; }
#else
template <uint32_t M> P15_FN uint32_t p15_sel(uint32_t a, uint32_t b) { return (a & M) | (b & ~M); }
P15_FN uint32_t p15_even(uint32_t a) { return a & 0x55555555u; }
#endif
// 2枚重ねの倍率 16bit → 2つの小数。そのまま小数のビットとして読む: 上の9bit = 指数4・仮数5、下の7bit = 指数2・仮数5。単位は P15_UNIT
#define P15_UNIT 0.015625f
#ifdef __CUDACC__
P15_FN float p15_f(uint32_t v) { return __uint_as_float(v); }
#else
P15_FN float p15_f(uint32_t v) { float f; memcpy(&f, &v, 4); return f; }
#endif
P15_FN void p15_scale2(const uint32_t v, const int hi, float & a, float & b) {  // hi: 32bit の上半分か
    a = p15_f((hi ? (v >> 5) & 0x07fc0000u : (v & 0xff80u) << 11) + 0x38000000u);  // 2^-15 〜 2
    b = a*p15_f((hi ? (v & 0x007f0000u) << 2 : (v & 0x7fu) << 18) + 0x3d800000u);    // その 1/16 〜 1 倍
}
struct p15_hist { uint32_t a[2], b[3], c[3]; };  // 前の組のビット ([0] が1つ前)

// 段の番号の3つの面 → 4ビットずつ 32個。n[k] の t 番目は、列 4*(2k + (t>>2)) + (t&3)
P15_FN void p15_nib(uint32_t p0, uint32_t p1, uint32_t p2, uint32_t (&n)[4]) {
    const uint32_t c0 = p15_sel<0x55555555u>(p0, p1 << 1), c1 = p15_sel<0x55555555u>(p0 >> 1, p1), d0 = p15_even(p2), d1 = p15_even(p2 >> 1);
    n[0] = p15_sel<0x33333333u>(c0, d0 << 2); n[1] = p15_sel<0x33333333u>(c1, d1 << 2); n[2] = p15_sel<0x33333333u>(c0 >> 2, d0); n[3] = p15_sel<0x33333333u>(c1 >> 2, d1);
}
template <uint32_t HI, int NC>
P15_FN void p15_dot(const uint32_t LO, const uint32_t (&n)[4], const int (&u)[NC][8], int (&s)[NC]) {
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
#define P15_LO0 0xefdbbf82u
#define P15_LO1 0xf8d8bd81u
template <int NC>
P15_FN void p15_pair(const uint32_t (&lo)[2], uint32_t A, uint32_t B, uint32_t C, p15_hist & h, const int (&u)[NC][8], int (&s0)[NC], int (&s1)[NC]) {
    uint32_t n[4];
    p15_nib(p15_x3(p15_x3(h.b[0], h.c[0], h.c[1]), h.a[1], h.b[2]), p15_x3(h.c[0], h.b[1], h.a[1]), p15_x3(A, h.c[0], h.a[0]) ^ p15_x3(h.b[1], h.c[1], h.c[2]), n);
    p15_dot<0x7e412511u, NC>(lo[0], n, u, s0);
    const uint32_t q = p15_x3(h.a[0], h.b[1], h.b[2]);
    p15_nib(h.c[0] ^ h.c[1], p15_x3(B, A, q), p15_x3(C, h.a[1], q), n);
    p15_dot<0x7f432808u, NC>(lo[1], n, u, s1);
    h.a[1] = h.a[0]; h.a[0] = A; h.b[2] = h.b[1]; h.b[1] = h.b[0]; h.b[0] = B; h.c[2] = h.c[1]; h.c[1] = h.c[0]; h.c[0] = C;
}
// どの行でも単独で読むもの (まとめて計算する mmq 用)。row: 行の通し番号、c: 32個のかたまりの番号、z: 何枚目か。v[l] は列 4*l 〜 4*l+3 の int8 4つ
template <int ST>
P15_FN uint32_t p15_word(const uint8_t * x, const int P, const int back, const int bpr, const int c, const int z, const int k) {
    if ((P & 127) < back) return 0u;  // 並びの始まりより前は 0
    const int Q = P - back, w = ST == 1 ? 3*(Q & 1) + k : 6*(Q & 1) + 3*z + k, sh = ST == 1 ? 1 : 2;
    const uint8_t * b = x + (size_t) (Q >> 1)*(4*bpr*(ST == 1 ? 50 : 98)) + 8*bpr;
    return *(const uint32_t *) (b + (size_t) ((w >> sh)*(8*bpr) + c)*(4 << sh) + 4*(w & ((1 << sh) - 1)));
}
template <int ST>
P15_FN void p15_row(const uint8_t * x, const int row, const int bpr, const int c, const int z, uint32_t (&v)[8]) {
    const int P = row >> 1;
#define P15_W(b, k) p15_word<ST>(x, P, b, bpr, c, z, k)
    const uint32_t A = P15_W(0, 0), a0 = P15_W(1, 0), a1 = P15_W(2, 0), b0 = P15_W(1, 1), b1 = P15_W(2, 1), b2 = P15_W(3, 1), c0 = P15_W(1, 2), c1 = P15_W(2, 2);
    uint32_t n[4], lo = P15_LO0, hi = 0x7e412511u;
    if (!(row & 1)) p15_nib(p15_x3(p15_x3(b0, c0, c1), a1, b2), p15_x3(c0, b1, a1), p15_x3(A, c0, a0) ^ p15_x3(b1, c1, P15_W(3, 2)), n);
    else { const uint32_t q = p15_x3(a0, b1, b2); lo = P15_LO1; hi = 0x7f432808u; p15_nib(c0 ^ c1, p15_x3(P15_W(0, 1), A, q), p15_x3(P15_W(0, 2), a1, q), n); }
#undef P15_W
#pragma unroll
    for (int k = 0; k < 4; ++k) { v[2*k] = p15_perm(lo, hi, n[k]); v[2*k + 1] = p15_perm(lo, hi, n[k] >> 16); }
}
template <int ST>
P15_FN uint32_t p15_sc(const uint8_t * x, const int row, const int bpr, const int kb) { return ((const uint16_t *) (x + (size_t) (row >> 2)*(4*bpr*(ST == 1 ? 50 : 98))))[4*kb + (row & 3)]; }
// 2枚を1つの int8 にまとめる: (q1*a + q2*b)/(a + b)。f = 256*b/(a + b)
P15_FN uint32_t p15_mix(uint32_t q1, uint32_t q2, const uint32_t f) {
    q1 ^= 0x80808080u; q2 ^= 0x80808080u; const uint32_t g = 256u - f;
    const uint32_t l = (q1 & 0x00ff00ffu)*g + (q2 & 0x00ff00ffu)*f + 0x00800080u, h = ((q1 >> 8) & 0x00ff00ffu)*g + ((q2 >> 8) & 0x00ff00ffu)*f + 0x00800080u;
    return (((l >> 8) & 0x00ff00ffu) | (h & 0xff00ff00u)) ^ 0x80808080u;
}
// 2.06bit (tr3 と同じ符号) の新しい並び: 4行で [256個ごとに4行ぶんの倍率][(A0 B0 A1 B1) を32個ごとに][(A2 B2 A3 B3) を32個ごとに]。k 行前の語 (i: 0=A, 1=B)
P15_FN uint32_t f20_word(const uint8_t * x, const int row, const int back, const int bpr, const int c, const int i) {
    if ((row & 255) < back) return 0u;
    const int r = row - back; return ((const uint32_t *) (x + (size_t) (r >> 2)*(264*bpr) + 8*bpr))[((size_t) ((r >> 1) & 1)*(8*bpr) + c)*4 + 2*(r & 1) + i];
}
P15_FN uint32_t f20_sc(const uint8_t * x, const int row, const int bpr, const int kb) { return ((const uint16_t *) (x + (size_t) (row >> 2)*(264*bpr)))[4*kb + (row & 3)]; }
