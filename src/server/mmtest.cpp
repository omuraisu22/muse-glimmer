// 重み1枚の掛け算が、1語ずつでもまとめて (N語) でも同じ答えになるかの確かめ。GPU の計算をはさむ DLL (src/gpu/proxy.c) ごと、本物の ggml-cuda.dll を通す。
// 使い方: muse-mm.exe モデル.gguf 層,層,…  (環境変数 MUSE_TR などは起動ファイルと同じ)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <vector>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <algorithm>
int main(int c,char**v){if(c<3)return 1;ggml_backend_load_all();auto*dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);if(!dev){printf("GPU がありません\n");return 2;}auto*be=ggml_backend_dev_init(dev,nullptr);
 ggml_context*mc=nullptr;gguf_init_params gp={true,&mc};auto*g=gguf_init_from_file(v[1],gp);if(!g)return 3;FILE*f=fopen(v[1],"rb");int bad=0;
 for(const char*z=v[2];*z;){int l=atoi(z);while(*z&&*z!=',')z++;if(*z)z++;
  for(const char*nm:{"attn_q","attn_k","attn_v","attn_gate","attn_output","ffn_gate","ffn_up","ffn_down"}){std::string n="blk."+std::to_string(l)+"."+nm+".weight";auto id=gguf_find_tensor(g,n.c_str());if(id<0)continue;auto*t=ggml_get_tensor(mc,n.c_str());
   ggml_init_params ip={ggml_tensor_overhead()*4,nullptr,true};auto*wc=ggml_init(ip);auto*w=ggml_new_tensor_2d(wc,t->type,t->ne[0],t->ne[1]);ggml_set_name(w,n.c_str());auto*wb=ggml_backend_alloc_ctx_tensors(wc,be);if(!wb){printf("メモリが足りません\n");return 4;}ggml_backend_buffer_set_usage(wb,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
   std::vector<char>d(ggml_nbytes(w));_fseeki64(f,(long long)(gguf_get_data_offset(g)+gguf_get_tensor_offset(g,id)),SEEK_SET);if(fread(d.data(),1,d.size(),f)!=d.size())return 5;ggml_backend_tensor_set(w,d.data(),0,d.size());
   const int C=(int)t->ne[0],R=(int)t->ne[1];std::mt19937 r(7);std::normal_distribution<float>nd;std::vector<float>x((size_t)64*C),amp(C),ref;for(auto&a:amp)a=std::exp(nd(r));for(int i=0;i<64;i++)for(int j=0;j<C;j++)x[(size_t)i*C+j]=nd(r)*amp[j];
   auto run=[&](int N,int from,std::vector<float>&o){ggml_init_params ip={ggml_tensor_overhead()*8+ggml_graph_overhead(),nullptr,true};auto*gc=ggml_init(ip);auto*xt=ggml_new_tensor_2d(gc,GGML_TYPE_F32,C,N);auto*y=ggml_mul_mat(gc,w,xt);auto*gr=ggml_new_graph(gc);ggml_build_forward_expand(gr,y);auto*b=ggml_backend_alloc_ctx_tensors(gc,be);ggml_backend_tensor_set(xt,x.data()+(size_t)from*C,0,(size_t)N*C*4);ggml_backend_graph_compute(be,gr);o.resize((size_t)N*R);ggml_backend_tensor_get(y,o.data(),0,(size_t)N*R*4);ggml_backend_buffer_free(b);ggml_free(gc);};
   ref.resize((size_t)64*R);for(int i=0;i<64;i++){std::vector<float>o;run(1,i,o);std::copy(o.begin(),o.end(),ref.begin()+(size_t)i*R);}
   printf("%s %s:",n.c_str(),ggml_type_name(w->type));
   for(int N:{2,3,4,8,9,12,16,17,24,25,32,33,40,48,56,64}){std::vector<float>o;run(N,0,o);double e=0,s=0;for(size_t i=0;i<o.size();i++){e+=(double)(o[i]-ref[i])*(o[i]-ref[i]);s+=(double)ref[i]*ref[i];}e=std::sqrt(e/s);if(!(e<.03))bad++;printf(" %d:%s%.4f",N,e<.03?"":"★",e);}
   printf("\n");fflush(stdout);ggml_backend_buffer_free(wb);ggml_free(wc);}}
 printf("ちがいが大きいもの %d個\n",bad);return 0;}
