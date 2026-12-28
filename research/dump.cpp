// 途中の値 (名前つき) も書き出す
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
static FILE*O;static std::vector<std::string> want;
static bool cb(ggml_tensor*t,bool ask,void*){
  std::string n=t->name;bool ok=false;
  for(auto&w:want)if(n==w)ok=true;
  if(ask)return ok;
  if(ok){std::vector<float> f(ggml_nelements(t));
    if(t->type!=GGML_TYPE_F32){fprintf(stderr,"%s type %d\n",t->name,t->type);return true;}
    // 並びが連続でないこともある
    std::vector<char> raw(ggml_nbytes(t));ggml_backend_tensor_get(t,raw.data(),0,raw.size());size_t k=0;
    for(int d=0;d<t->ne[3];d++)for(int c=0;c<t->ne[2];c++)for(int b=0;b<t->ne[1];b++)for(int a=0;a<t->ne[0];a++)f[k++]=*(float*)(raw.data()+d*t->nb[3]+c*t->nb[2]+b*t->nb[1]+a*t->nb[0]);
    char nm[64]={0};strncpy(nm,t->name,63);fwrite(nm,1,64,O);int ne[4]={(int)t->ne[0],(int)t->ne[1],(int)t->ne[2],(int)t->ne[3]};fwrite(ne,4,4,O);fwrite(f.data(),4,k,O);}
  return true;}
int main(int c,char**v){
  std::vector<int> id;FILE*f=fopen(v[2],"rb");int x;while(fread(&x,4,1,f)==1)id.push_back(x);fclose(f);
  O=fopen(v[3],"wb");for(int i=5;i<c;i++)want.push_back(v[i]);
  auto mp=llama_model_default_params();mp.n_gpu_layers=0;mp.load_mode=LLAMA_LOAD_MODE_MMAP;
  auto*m=llama_model_load_from_file(v[1],mp);if(!m)return 1;
  auto cp=llama_context_default_params();cp.n_ctx=2048;cp.n_batch=2048;cp.n_ubatch=512;cp.n_threads=2;cp.n_threads_batch=2;cp.cb_eval=cb;
  cp.flash_attn_type=atoi(v[4])?LLAMA_FLASH_ATTN_TYPE_ENABLED:LLAMA_FLASH_ATTN_TYPE_DISABLED;
  auto*k=llama_init_from_model(m,cp);if(!k)return 2;
  int n=id.size();auto b=llama_batch_init(n,0,1);b.n_tokens=n;
  for(int i=0;i<n;i++){b.token[i]=id[i];b.pos[i]=i;b.n_seq_id[i]=1;b.seq_id[i][0]=0;b.logits[i]=1;}
  if(llama_decode(k,b))return 3;
  fclose(O);printf("%d語\n",n);
}
