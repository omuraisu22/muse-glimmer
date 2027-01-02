// 「清書」: GPU が FFN をあらく計算したあと、CPU が、単語ごとに誤差が大きそうな部品だけ、足りない分を計算する
#pragma once
#include <stdint.h>
#define FN_E 6656
#define FN_F 19968
#define FN_ROW 5056     // 1つの部品: 倍率3つ (64バイト)、gate・up・down の 2bit の行 1664バイトずつ
#define FN_NB 78        // 部品 256個ずつのまとまりの数
#define FN_NT 64        // まとめて計算する語の上限
#define FN_TH 32        // 手伝うスレッドの上限
typedef struct { uint16_t j, t, a, u; } fn_ent;  // 部品の番号、何語目か、GPU の gate と up の答え (半精度)
typedef struct { uint32_t at, n; volatile uint32_t seq; uint32_t pad; } fn_tab;  // まとまりごとの、リストの中の場所と数。seq が仕事の番号になったら、読んでよい
typedef struct { int layer, nt; const int8_t * y; const volatile uint32_t * ytag; const fn_tab * tab; const fn_ent * list; float * out; volatile uint32_t * done; } fn_job;  // ytag: y の 256個ごとの、書き終わった印 (語数 × 26)
typedef struct { int n; const uint8_t * rows[64]; const uint16_t * map[64]; float dy[64], tau[64], cut[64]; const float * cst[64]; } fn_model;  // 層ごと。map: 部品の番号 → 何行目か (メモリに置かない部品は 0xffff)。cst: GPU に送る、部品ごとの数2つ (置かない部品は 0 なので、選ばれない)。cut: 直しがこれより小さい部品は、down の行を読まない
extern fn_model FM;
int fn_open(const char * path);                       // ファイルを読んで、メモリに固定する。返り値: 層の数 (だめなら 0)
void fn_part(const fn_job * q, int b, const int8_t * y, const int32_t * ys, float * acc, char * used);  // まとまり b の分を acc (語数 × E) に足す
uint32_t fn_next(void);                               // 次に入れる仕事の番号 (1から)
void fn_push(const fn_job * q);                       // 仕事を列に入れる。答えができたら *done が、その番号になる
void fn_idle(int ith);                                // 手のあいたスレッドが、くり返し呼ぶ
int fn_busy(void);                                    // 終わっていない仕事があるか
void fn_stat(double * r);                             // 終わった仕事の数、選んだ部品の合計、語数の合計、計算の時間の合計 (マイクロ秒)、手伝ったスレッドの合計
