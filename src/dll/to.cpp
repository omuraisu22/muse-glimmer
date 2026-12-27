// 単語を選ぶ計算の試験: to out1b.bin W(Q8_0行, V x E) x.bin
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
int main(int c,char**v){const int64_t E=6656,V=110240;int nt=atoi(v[3]),th=atoi(v[4]);ggml_init_params p{(size_t)1100<<20,nullptr,false};ggml_context*g=ggml_init(p);
 ggml_tensor*w=ggml_new_tensor_2d(g,GGML_TYPE_Q8_0,E,V);FILE*f=fopen(v[1],"rb");if(fread(w->data,1,ggml_nbytes(w),f)!=ggml_nbytes(w))return 1;fclose(f);
 ggml_tensor*x=ggml_new_tensor_2d(g,GGML_TYPE_F32,E,nt);f=fopen(v[2],"rb");if(fread(x->data,4,E*nt,f)!=(size_t)E*nt)return 2;fclose(f);
 std::vector<float>r[2];for(int k=0;k<2;k++){ggml_set_name(w,k?"output.weight":"zz");ggml_tensor*d=ggml_mul_mat(g,w,x);ggml_cgraph*gr=ggml_new_graph(g);ggml_build_forward_expand(gr,d);int64_t best=1e18;for(int i=0;i<(k?60:2);i++){int64_t t=ggml_time_us();ggml_graph_compute_with_ctx(g,gr,th);t=ggml_time_us()-t;if(t<best)best=t;}printf("%s %.2fms\n",k?"新":"元",best/1e3);r[k].assign((float*)d->data,(float*)d->data+V*nt);}
 for(int t=0;t<nt;t++){int a=0,b=0,ex=0;double e2=0;for(int i=0;i<V;i++){float A=r[0][t*V+i],B=r[1][t*V+i];if(A>r[0][t*V+a])a=i;if(B>r[1][t*V+b])b=i;ex+=A==B;e2+=(A-B)*(A-B);}if(t<6)printf(" %d 1位 %d/%d 正確に計算 %d 残りの誤差 %.2f\n",t,a,b,ex,sqrt(e2/(V-ex+1))*.196);}
}
