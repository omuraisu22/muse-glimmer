// llama.cpp の本物の計算で、文章の各位置の確率の表を出す (作業場の計算と比べる用)
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int c,char**v){
  std::vector<int> id;FILE*f=fopen(v[2],"rb");int x;while(fread(&x,4,1,f)==1)id.push_back(x);fclose(f);
  auto mp=llama_model_default_params();mp.n_gpu_layers=0;mp.load_mode=LLAMA_LOAD_MODE_MMAP;
  auto*m=llama_model_load_from_file(v[1],mp);if(!m)return 1;
  auto cp=llama_context_default_params();cp.n_ctx=2048;cp.n_batch=2048;cp.n_ubatch=512;cp.n_threads=2;cp.n_threads_batch=2;
  auto*k=llama_init_from_model(m,cp);if(!k)return 2;
  int n=id.size();auto b=llama_batch_init(n,0,1);b.n_tokens=n;
  for(int i=0;i<n;i++){b.token[i]=id[i];b.pos[i]=i;b.n_seq_id[i]=1;b.seq_id[i][0]=0;b.logits[i]=1;}
  if(llama_decode(k,b))return 3;
  int V=llama_vocab_n_tokens(llama_model_get_vocab(m));f=fopen(v[3],"wb");
  for(int i=0;i<n;i++)fwrite(llama_get_logits_ith(k,i),4,V,f);
  fclose(f);printf("%d語 %d\n",n,V);
}
