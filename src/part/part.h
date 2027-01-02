// 「分け合い」: FFN の部品 (19,968個) のうち、大事なものを CPU が 4bit で持って、GPU が残りの部品を計算しているあいだに計算する。答えは、GPU が FFN の出口の正規化の前に足す
#pragma once
#include <stdint.h>
#include <stddef.h>
#define PT_E 6656
#define PT_F 19968
#define PT_RB 3328      // 4bit の行 1本のバイト数。128個ごとに64バイト: 32バイトの下4bit が 0〜31番、上4bit が 32〜63番、次の32バイトが 64〜127番
#define PT_NT 64        // まとめて計算する語の上限
#define PT_TH 32        // 手伝うスレッドの上限
#define PT_BELL 256
#define PT_RG 4         // 受け渡しの場所の数 (層の番号 % 4)
typedef struct { volatile uint32_t job, seq; } pt_bell;  // GPU が仕事を始めた知らせ。job: 層 | 語数 << 8
typedef struct { size_t done, done2, tag, out, out2, y, size; } pt_lay;  // done: 終わった仕事の番号、tag: y の 256個ごとの、書き終わった印 (語数 × 26)、out: 答え (語数 × E)、y: 入力の int8 (回転したもの)。done2・out2: 「あと足し」の番号と答え
static inline pt_lay pt_layout(int nt) { pt_lay r; const size_t m = 255; r.done = 0; r.done2 = 128; r.tag = 256; r.out = (r.tag + (size_t) nt*26*4 + m) & ~m; r.y = (r.out + (size_t) nt*PT_E*4 + m) & ~m; r.out2 = (r.y + (size_t) nt*PT_E + m) & ~m; r.size = (r.out2 + (size_t) nt*PT_E*4 + 4095) & ~(size_t) 4095; return r; }
typedef struct {
    int n, first, nc[64];                                // 層の数、GPU が FFN を計算するはじめの層、層ごとの CPU の部品の数
    const uint8_t * g[64], * u[64], * d[64];             // gate・up (入力は回転したもの)・down の 4bit の行 (0〜15、8 が 0)
    const float * sg[64], * su[64], * sd[64];            // 部品ごとの倍率
    const float * bu[64], * bd[64];                      // 読み飛ばすかどうかの目安: |silu(gate)| × bu、|部品の答え| × bd が cut より小さければ、続きの行を読まない
    const float * od[64];                                // down の、出力の場所ごとの倍率 (E 個)
    float dy[64], cut[64];                               // 入力の int8 の目盛り、読み飛ばすしきい値
    // 「あと足し」: 圧縮で残ったずれを、FFN の入力からの直線の式 (nr 個に縮めて広げる) で取り戻す。部品の計算が終わったあと、GPU が次の層の注意を計算しているあいだに計算する
    int nr[64]; const uint8_t * P[64], * M[64]; const float * sp[64], * sm[64], * om[64], * bm[64];  // 縮める行・広げる行 (4bit、部品の行と同じ並び)、その倍率、出力の場所ごとの倍率と、足す数。出力は回転したまま
} pt_model;
extern pt_model PM;
int pt_open(const char * path);                          // ファイル (MUSEPRT1) を読んで、メモリに固定する。返り値: 層の数 (だめなら 0)
void pt_start(uint8_t * host, pt_bell * bell);           // 受け渡しの場所 (PT_RG 個ぶん) と、知らせの場所 (4096 バイト)
void pt_idle(int ith);                                   // 手のあいたスレッドが、くり返し呼ぶ
int pt_busy(void);                                       // 終わっていない仕事があるか
void pt_stat(double * r);                                // 仕事の数、語数の合計、計算の時間の合計 (us)、手伝ったスレッドの合計、up を読んだ部品、down を読んだ部品、1語の仕事の数・時間、あと足しの数・(部品が終わってからの) 時間。10個
void * pt_grab(size_t n);
extern int pt_nap;                                       // 仕事がないとき、知らせを見張りながら眠る長さ (CPU の時計の数。0 なら眠らない)
