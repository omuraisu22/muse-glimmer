// llama.cpp の中で使う計算。名前の 1〜8 は一度に計算する語の数、g は ゲート＋up、w は down (入力 19,968 個) の1語 (128行ずつ)、s は注意の1語 (64行ずつに細かく分けて、GPU 全体で計算する)
#include "fast.cuh"
#ifndef RBS
#define RBS 64
#endif
#define RBW 128
#define SET(f, F, REGW, RW) \
FMV(f##_mv1, F, 1, false, 256, 72) FMV(f##_mv2, F, 2, false, 256, 96) FMV(f##_mv3, F, 3, false, 256, 96) FMV(f##_mv4, F, 4, false, 256, 96) \
FMV(f##_mv5, F, 5, false, 256, 128) FMV(f##_mv6, F, 6, false, 256, 128) FMV(f##_mv7, F, 7, false, 256, 168) FMV(f##_mv8, F, 8, false, 256, 168) \
FMV(f##_mv1g, F, 1, true, 256, 72) FMV(f##_mv1w, F, 1, false, RW, REGW) FMV(f##_mv1s, F, 1, false, RBS, 72)
SET(f15, F15, 72, RBW)
SET(f20, F20, 72, RBW)
SET(f30, F30, 72, RBW)
FMVP(f15_mv1p, F15, 80) FMVP(f20_mv1p, F20, 80) FMVP(f30_mv1p, F30, 80)
