// 自作の形式の計算を1つのファイルにまとめる (MUSE_TR_ALL=1 用): 2.06bit・1.56bit・3.06bit の 1〜8語ずつと、まとめて計算 (mmq)、入力の回転
#include "src/template-instances/mmq-instance-iq2_xxs.cu"
#include "src/template-instances/mmq-instance-iq1_s.cu"
#include "src/template-instances/mmq-instance-iq3_xxs.cu"
#include "kernels.cu"
#include "rot.cu"
#include "fine.cu"
#include "kv.cu"
#include "out.cu"
