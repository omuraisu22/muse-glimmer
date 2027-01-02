// 「清書」: GPU が FFN をあらく計算したあと、CPU が、単語ごとに誤差が大きそうな部品だけ、足りない分を計算する
#pragma once
#include <stdint.h>
#include <stddef.h>
#define FN_E 6656
#define FN_F 19968
#define FN_ROW 5056     // 1つの部品: 倍率3つ (64バイト)、gate・up・down の 2bit の行 1664バイトずつ
#define FN_NB 78        // 部品 256個ずつのまとまりの数
#define FN_NT 64        // まとめて計算する語の上限
#define FN_TH 32        // 手伝うスレッドの上限
#define FN_BELL 256
#define FN_RG 4         // 受け渡しの場所の数。層の番号 % 4 の場所を使う (答えを足し終わってから次の層に進むので、ぶつからない)
typedef struct { uint16_t j, t, a, u; } fn_ent;  // 部品の番号、何語目か、GPU の gate と up の答え (半精度)
typedef struct { uint32_t at, n; volatile uint32_t seq; uint32_t pad; } fn_tab;  // まとまりごとの、リストの中の場所と数。seq が仕事の番号になったら、読んでよい
typedef struct { volatile uint32_t job, seq; } fn_bell;  // GPU が仕事を始めた知らせ。job: 層 | 語数 << 8
typedef struct { size_t done, tag, tab, list, out, y, size; int cap; } fn_lay;  // 受け渡しの場所の中の並び。done: 終わった仕事の番号、tag: y の 256個ごとの、書き終わった印 (語数 × 26)、cap: まとまり1つ・1語あたりの上限
static inline fn_lay fn_layout(int nt) {
    fn_lay r; const size_t m = 255; r.cap = nt <= 4 ? 256 : 112; r.done = 0; r.tag = 256; r.tab = (r.tag + (size_t) nt*26*4 + m) & ~m; r.list = (r.tab + FN_NB*sizeof(fn_tab) + m) & ~m; r.out = (r.list + (size_t) FN_NB*nt*r.cap*8 + m) & ~m; r.y = (r.out + (size_t) nt*FN_E*4 + m) & ~m; r.size = (r.y + (size_t) nt*FN_E + 4095) & ~(size_t) 4095; return r;
}
typedef struct { int n; const uint8_t * rows[64]; const uint16_t * map[64]; float dy[64], tau[64], cut[64]; const float * cst[64]; } fn_model;  // 層ごと。map: 部品の番号 → 何行目か (メモリに置かない部品は 0xffff)。cst: GPU に送る、部品ごとの数2つ (置かない部品は 0 なので、選ばれない)。cut: 直しがこれより小さい部品は、down の行を読まない
extern fn_model FM;
int fn_open(const char * path);                       // ファイルを読んで、メモリに固定する。返り値: 層の数 (だめなら 0)
void fn_part(int layer, const fn_ent * e, int n, const int8_t * y, const int32_t * ys, float * acc, char * used);  // リストの n個の分を acc (語数 × E) に足す
void fn_start(uint8_t * host, fn_bell * bell);        // 受け渡しの場所 (4つ分) と、知らせの場所
void fn_idle(int ith);                                // 手のあいたスレッドが、くり返し呼ぶ
int fn_busy(void);                                    // 終わっていない仕事があるか
void fn_stat(double * r);                             // 終わった仕事の数、選んだ部品の合計、語数の合計、計算の時間の合計 (マイクロ秒)、手伝ったスレッドの合計
