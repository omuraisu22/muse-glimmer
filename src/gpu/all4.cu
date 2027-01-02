// 自作の形式の計算を1つのファイルにまとめる: tr3 (2.06bit) と p15 (1.56bit・3.06bit)、入力の回転。1〜8語ずつ。IQ2_XXS の入れ物の tr3 だけは、まとめて計算 (mmq) と小数に戻す計算もある
#include "src/mmvq.cu"
#include "src/template-instances/mmq-instance-iq2_xxs.cu"
#include "src/convert.cu"
#include "tr3_fast.cu"
#include "p15_fast.cu"
#include "rot.cu"
