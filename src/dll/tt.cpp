#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
int main(){ggml_init_params p{(size_t)64<<20,nullptr,false};ggml_context*g=ggml_init(p);const int N=110240;ggml_tensor*x=ggml_new_tensor_1d(g,GGML_TYPE_F32,N);for(int i=0;i<N;i++)((float*)x->data)[i]=(i-N/2)*1e-4f;ggml_tensor*y=ggml_tanh(g,x);ggml_cgraph*gr=ggml_new_graph(g);ggml_build_forward_expand(gr,y);int64_t b=1e9;for(int i=0;i<20;i++){int64_t t=ggml_time_us();ggml_graph_compute_with_ctx(g,gr,2);t=ggml_time_us()-t;if(t<b)b=t;}double m=0;for(int i=0;i<N;i++)m=fmax(m,fabs(((float*)y->data)[i]-tanh(((float*)x->data)[i])));printf("%ldus 最大誤差 %.1e\n",(long)b,m);}
