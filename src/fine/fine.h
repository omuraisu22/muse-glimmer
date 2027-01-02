// 「清書」: GPU が FFN をあらく計算したあと、CPU が、単語ごとに誤差が大きそうな部品だけ、足りない分を計算する
#pragma once
#include <stdint.h>
#include <stddef.h>
#define FN_E 6656
#define FN_F 19968
#define FN_RA 3392      // 1つの部品の前半: 倍率3つ (64バイト)、gate・up の 2bit の行 1664バイトずつ
#define FN_RD 1664      // 後半: down の 2bit の行。直しが大きい部品だけ読むので、別の場所にまとめて置く
#define FN_NB 78        // 部品 256個ずつのまとまりの数 (いちばん多いとき)
#define FN_NT 64        // まとめて計算する語の上限
#define FN_TH 32        // 手伝うスレッドの上限
#define FN_BELL 256
#define FN_RG 4         // 受け渡しの場所の数。層の番号 % 4 の場所を使う (答えを足し終わってから次の層に進むので、ぶつからない)
typedef struct { uint16_t j, t, a, u; } fn_ent;  // 部品の行の番号 (よく選ばれる順)、何語目か、GPU の gate と up の答え (半精度)
typedef struct { uint32_t at, n; volatile uint32_t seq; uint32_t nb; } fn_tab;  // まとまりごとの、リストの中の場所と数 (nb: まとまりの数。下の16bit: 全部の数、上の16bit: そのうち、先に並んでいる大事なものの数)。seq が仕事の番号になったら、読んでよい
typedef struct { volatile uint32_t job, seq; } fn_bell;  // GPU が仕事を始めた知らせ。job: 層 | 語数 << 8
typedef struct { size_t done, tag, tab, list, out, y, size; int cap; } fn_lay;  // 受け渡しの場所の中の並び。done: 終わった仕事の番号、tag: y の 256個ごとの、書き終わった印 (語数 × 26)、cap: まとまり1つ・1語あたりの上限
static inline fn_lay fn_layout(int nt) {
    fn_lay r; const size_t m = 255; r.cap = 256; r.done = 0; r.tag = 256; r.tab = (r.tag + (size_t) nt*26*4 + m) & ~m; r.list = (r.tab + FN_NB*sizeof(fn_tab) + m) & ~m; r.out = (r.list + (size_t) FN_NB*nt*r.cap*8 + m) & ~m; r.y = (r.out + (size_t) nt*FN_E*4 + m) & ~m; r.size = (r.y + (size_t) nt*FN_E + 4095) & ~(size_t) 4095; return r;
}
typedef struct { int n, first, nb[64]; const uint8_t * ra[64], * rd[64], * re[64]; const uint16_t * perm[64], * ix[64]; const float * cst[64], * freq[64], * te[64]; float dy[64], tau[64], cut[64], cut2[64]; } fn_model;  // first: GPU が FFN を計算する、はじめの層 (0 なら、ファイルの中のはじめの層)。ほかは層ごと。nb: 256行ずつのまとまりの数、ra・rd: 行の前半と後半、perm: 何行目か → 部品の番号 (GPU に送る)、cst: 行ごとの数2つ (GPU に送る)、freq: 選ばれる割合 (調べもの用)、cut: 直しがこれより小さい部品は、down の行を読まない
// re: GPU の down の重みに足りない分 (元の重み − GPU の重み) の 2bit の行。いつも大きく動く部品の分だけ。ix: 行 → re の何行目か (0xffff なら、ない)、te: その倍率、cut2: 部品の答え × te がこれより小さければ読まない
extern fn_model FM;
int fn_open(const char * path);                       // ファイルを読んで、メモリに固定する。返り値: 層の数 (だめなら 0)
void fn_part(int layer, const fn_ent * e, int n, const int8_t * y, const int32_t * ys, float * acc, char * used, uint32_t pre);  // リストの n個の分を acc (語数 × E) に足す。pre: 先に計算してある行を使ってよい仕事の番号 (0 なら使わない)
#define FN_HS 2048  // 知らせの場所の中の、GPU が書く数の場所。0・1: 待った時間と回数、4: 「もうすぐ足す」仕事の番号
void fn_start(uint8_t * host, fn_bell * bell);        // 受け渡しの場所 (4つ分) と、知らせの場所 (4096 バイト)
extern int fn_hard;                                   // 1 なら、「もうすぐ足す」の知らせが来たら、残りをあきらめて、そこまでの分を出す (GPU を待たせない)
extern int fn_ahead;                                  // 先回りして計算しておく行の数の上限 (0 なら、先回りしない)
void fn_idle(int ith);                                // 手のあいたスレッドが、くり返し呼ぶ
int fn_busy(void);                                    // 終わっていない仕事があるか
void fn_stat(double * r);                             // 終わった仕事の数、選んだ部品の合計、語数の合計、計算の時間の合計 (マイクロ秒)、手伝ったスレッドの合計、先に計算した行の合計、あきらめた部品の合計、1語ずつのときの (仕事の数、時間、部品の数、あきらめた数)
