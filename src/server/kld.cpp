// 同じ文章を1語ずつ読ませて、答えの確率を記録する・比べる。普段の会話と同じ計算 (1語ずつ) を通る。
// 使い方: muse-kld.exe モデル 文章.bin 書くファイル (あとは llama-server と同じ設定の一部)
// KCH=1,2,8,64 を付けると、文章を 1語・2語・8語・64語ずつまとめて読ませ、全部の語の確率を 書くファイル.c<数> に書く。まとめて読む計算が、1語ずつの計算と合っているかの確かめ
// 文章.bin: [本数] ([語数][答えの始まり] 番号…)。書くファイル: 答えの各語で、上位64個の番号と確率
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <algorithm>
int main(int c,char**v){if(c<4)return 1;ggml_backend_load_all();auto mp=llama_model_default_params();mp.n_gpu_layers=99;int ncf=getenv("NCFFN")?atoi(getenv("NCFFN")):11;
 std::vector<std::string>pat;std::vector<llama_model_tensor_buft_override>ov;auto*cpu=ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
 for(int i=0;i<ncf;i++)pat.push_back("blk\\."+std::to_string(i)+"\\.ffn_(up|down|gate)\\.weight");pat.push_back("\\boutput\\.weight");for(auto&p:pat)ov.push_back({p.c_str(),cpu});ov.push_back({nullptr,nullptr});mp.tensor_buft_overrides=ov.data();
 auto*m=llama_model_load_from_file(v[1],mp);if(!m)return 2;auto cp=llama_context_default_params();cp.n_ctx=2048;cp.n_batch=2048;cp.n_ubatch=64;cp.n_threads=cp.n_threads_batch=14;cp.type_k=cp.type_v=GGML_TYPE_Q8_0;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;auto*x=llama_init_from_model(m,cp);if(!x)return 3;
 {auto*reg=ggml_backend_dev_backend_reg(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));auto npool=(ggml_threadpool*(*)(ggml_threadpool_params*))ggml_backend_reg_get_proc_address(reg,"ggml_threadpool_new");ggml_threadpool_params tp;ggml_threadpool_params_init(&tp,14);tp.prio=(ggml_sched_priority)2;tp.poll=100;auto*p=npool(&tp);llama_attach_threadpool(x,p,nullptr);}
 int V=llama_vocab_n_tokens(llama_model_get_vocab(m));FILE*f=fopen(v[2],"rb"),*o=fopen(v[3],"wb");if(!f||!o)return 4;int n;if(fread(&n,4,1,f)!=1)return 5;auto*b=llama_batch_ext_init(x);double ms=0;long cnt=0;const int K=64;std::vector<std::pair<float,int>>q(V);
 auto top=[&](const float*l,FILE*w){float mx=-1e30f;for(int y=0;y<V;y++)mx=std::max(mx,l[y]);double s=0;for(int y=0;y<V;y++){if(l[y]>mx-30)s+=exp((double)l[y]-mx);q[y]={-l[y],y};}std::partial_sort(q.begin(),q.begin()+K,q.end());for(int y=0;y<K;y++){float r[2]={(float)q[y].second,(float)(exp(-(double)q[y].first-mx)/s)};fwrite(r,4,2,w);}};
 if(const char*kc=getenv("KCH")){std::vector<std::vector<int>>D;for(int d=0;d<n;d++){int h[2];if(fread(h,4,2,f)!=2)break;std::vector<int>t(h[0]);if((int)fread(t.data(),4,h[0],f)!=h[0])break;t.resize(std::min(h[0],2000));D.push_back(t);}
  for(const char*z=kc;*z;){int C=atoi(z);while(*z&&*z!=',')z++;if(*z)z++;FILE*w=fopen((std::string(v[3])+".c"+std::to_string(C)).c_str(),"wb");double ms=0;long cnt=0;
   for(auto&t:D){llama_memory_clear(llama_get_memory(x),true);int L=(int)t.size()-1;
    for(int i=0;i<L;){llama_batch_ext_clear(b);int k=std::min(C,L-i);for(int j=0;j<k;j++){int y=llama_batch_ext_add_token(b,0,t[i+j]);llama_pos p=i+j;llama_batch_ext_set_pos(b,y,&p);llama_batch_ext_set_output_logits(b,y,true);}double u=ggml_time_us();if(llama_process(x,LLAMA_PROCESS_TYPE_DECODE,b))return 8;llama_synchronize(x);ms+=(ggml_time_us()-u)/1e3;cnt+=k;for(int j=0;j<k;j++)top(llama_get_logits_ith(x,j),w);i+=k;}}
   fclose(w);printf("%d語ずつ: 1語 %.2f ms  ",C,ms/std::max(1L,cnt));fflush(stdout);}
  printf("\n");return 0;}
 for(int d=0;d<n;d++){int h[2];if(fread(h,4,2,f)!=2)break;std::vector<int>t(h[0]);if((int)fread(t.data(),4,h[0],f)!=h[0])break;llama_memory_clear(llama_get_memory(x),true);int L=std::min(h[0],2000),a=h[1];
  for(int i=0;i<a;){llama_batch_ext_clear(b);int k=std::min(64,a-i);for(int j=0;j<k;j++){int z=llama_batch_ext_add_token(b,0,t[i+j]);llama_pos p=i+j;llama_batch_ext_set_pos(b,z,&p);}if(llama_process(x,LLAMA_PROCESS_TYPE_DECODE,b))return 6;i+=k;}
  for(int i=a;i+1<L;i++){llama_batch_ext_clear(b);int z=llama_batch_ext_add_token(b,0,t[i]);llama_pos p=i;llama_batch_ext_set_pos(b,z,&p);llama_batch_ext_set_output_logits(b,z,true);double u=ggml_time_us();if(llama_process(x,LLAMA_PROCESS_TYPE_DECODE,b))return 7;llama_synchronize(x);ms+=(ggml_time_us()-u)/1e3;cnt++;
   top(llama_get_logits_ith(x,-1),o);}
  printf("%d/%d 本 %ld語 1語 %.2f ms\n",d+1,n,cnt,ms/std::max(1L,cnt));fflush(stdout);}
 fclose(o);return 0;}
