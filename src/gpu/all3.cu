// 自作の形式の計算を1つのファイルにまとめる: 1〜8語ずつ (mmvq)、まとめて (mmq)、小数に戻す (convert)
#include "src/mmvq.cu"
#include "src/template-instances/mmq-instance-iq2_xxs.cu"
#include "src/convert.cu"
#include "tr3_fast.cu"
