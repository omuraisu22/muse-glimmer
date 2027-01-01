#include "llama.h"
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "ggml-backend.h"
#include "ggml.h"
int main(int c,char**v){llama_log_set([](ggml_log_level l,const char*t,void*){if(l==GGML_LOG_LEVEL_ERROR)fputs(t,stderr);},0);ggml_backend_load_all();auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto*m=llama_model_load_from_file(v[1],mp);if(!m)return 1;auto cp=llama_context_default_params();cp.n_ctx=2048;cp.n_batch=512;cp.n_ubatch=64;cp.n_threads=cp.n_threads_batch=2;auto*x=llama_init_from_model(m,cp);int V=llama_vocab_n_tokens(llama_model_get_vocab(m));
 srand(3);int pos=0;double h=0,t=0;int nc=0;unsigned long long H=1469598103934665603ull;auto*b=llama_batch_ext_init(x);int N=c>2?atoi(v[2]):60;
 for(int i=0;i<N;i++){int n=i==0?100:1+rand()%5;if(i%17==9)n=30;llama_batch_ext_clear(b);for(int j=0;j<n;j++){int k=llama_batch_ext_add_token(b,0,rand()%(V-300));llama_pos p=pos+j;llama_batch_ext_set_pos(b,k,&p);llama_batch_ext_set_output_logits(b,k,i>0||j==n-1);}
  double a=ggml_time_us();if(llama_process(x,LLAMA_PROCESS_TYPE_DECODE,b)){printf("fail\n");return 2;}llama_synchronize(x);t+=ggml_time_us()-a;nc++;
  const float*l=llama_get_logits_ith(x,-1);const unsigned char*q=(const unsigned char*)l;for(size_t z=0;z<V*4ul;z+=7){H^=q[z];H*=1099511628211ull;}
  pos+=n;int back=rand()%n;pos-=back;llama_memory_seq_rm(llama_get_memory(x),0,pos,-1);}
 printf("答えの印 %llx  平均 %.3f ms  使い回し %d/%d\n",H,t/1000/nc,llama_perf_context(x).n_reused,nc);}
