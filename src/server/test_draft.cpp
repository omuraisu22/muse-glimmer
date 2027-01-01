#include "llama.h"
#include "llama-ext.h"
#include "../lc/common/muse-draft.h"
typedef std::vector<float> F; static double now(){return ggml_time_us()/1000.0;}
int main(int c,char**v){int T=atoi(v[2]),P=atoi(v[3]);llama_log_set([](ggml_log_level l,const char*t,void*){if(l==GGML_LOG_LEVEL_ERROR)fputs(t,stderr);},0);
 ggml_backend_load_all();auto mp=llama_model_default_params();mp.n_gpu_layers=0;auto*m=llama_model_load_from_file(v[1],mp);auto cp=llama_context_default_params();cp.n_ctx=4096;cp.n_batch=2048;cp.n_ubatch=64;cp.n_threads=cp.n_threads_batch=T;auto*x=llama_init_from_model(m,cp);llama_set_embeddings_nextn(x,true,true);
 muse_draft d;if(!d.load(v[1],4096,T)){printf("load %s\n",d.err.c_str());return 1;}
 int E=d.E3,D=d.H;srand(5);F f((size_t)E*P);for(auto&z:f){float u=0;for(int i=0;i<6;i++)u+=rand()%1000/1000.f-.5f;z=u*(rand()%50==0?8:1);}std::vector<int>t(P+8);for(auto&z:t)z=rand()%110000;
 auto*b=llama_batch_ext_init(x);F g((size_t)P*D);
 for(int i=0;i<P;i+=32){llama_batch_ext_clear(b);int n=std::min(32,P-i);for(int j=0;j<n;j++){llama_embd e{f.data()+(size_t)(i+j)*E,1,(size_t)E};int k=llama_batch_ext_add_embd(b,0,e);llama_pos p=i+j;llama_batch_ext_set_pos(b,k,&p);llama_batch_ext_set_output_embd(b,k,true);}if(llama_process(x,LLAMA_PROCESS_TYPE_ENCODE,b))return 2;memcpy(&g[(size_t)i*D],llama_get_embeddings_nextn(x),sizeof(float)*D*n);}
 auto dec=[&](int pos,int tok,const float*gg,bool out){llama_batch_ext_clear(b);int k=llama_batch_ext_add_token(b,0,tok);llama_embd e{(float*)gg,1,(size_t)D};llama_batch_ext_set_embd_token(b,k,e);llama_pos p=pos;llama_batch_ext_set_pos(b,k,&p);if(out)llama_batch_ext_set_output_logits(b,k,true);if(llama_process(x,LLAMA_PROCESS_TYPE_DECODE,b))exit(3);};
 auto top=[&](float&pr){const float*l=llama_get_logits_ith(x,-1);int n=llama_vocab_n_tokens(llama_model_get_vocab(m));std::vector<std::pair<float,int>>q(n);for(int z=0;z<n;z++)q[z]={-l[z],z};std::partial_sort(q.begin(),q.begin()+10,q.end());double s=0;for(int i=0;i<10;i++)s+=exp(-q[i].first+q[0].first);pr=1/s;return q[0].second;};
 {std::vector<muse_draft::row>R;std::vector<muse_draft::pick>o;for(int j=0;j<3;j++)R.push_back({j,t[j+1],&f[(size_t)j*E]});d.run(R,0,1,0.f,o);for(int j=0;j<3;j++){double e=0,n=0;for(int z=0;z<D;z++){e+=pow(d.G[j][z]-g[(size_t)j*D+z],2);n+=pow(g[(size_t)j*D+z],2);}printf("入口 %d 誤差 %.5f\n",j,sqrt(e/n));}
  for(int j=0;j<3;j++)dec(j,t[j+1],&g[(size_t)j*D],j==2);const float*l=llama_get_logits_ith(x,-1);double e=0,n=0;for(int z=0;z<d.NV;z++){e+=pow(l[d.d2t[z]]-d.lg[z],2);n+=pow(d.lg[z],2);}printf("出口の誤差 %.5f  例 %.3f %.3f | %.3f %.3f\n",sqrt(e/n),l[d.d2t[0]],d.lg[0],l[d.d2t[9]],d.lg[9]);llama_memory_seq_rm(llama_get_memory(x),0,0,-1);}
 int bad=0,tot=0;double dp=0,tm=0,tl=0;int nt=0;
 std::vector<muse_draft::row>R;std::vector<muse_draft::pick>o;
 int i=0;while(i<P-4){int n=i<P/2?std::min(32,P/2-i):1+rand()%3;bool pred=i>=P/2;R.clear();for(int j=0;j<n;j++)R.push_back({i+j,t[i+j+1],&f[(size_t)(i+j)*E]});
  double a=now();d.run(R,0,pred?3:0,0.f,o);if(pred){tm+=now()-a;nt++;}
  a=now();for(int j=0;j<n;j++)dec(i+j,t[i+j+1],&g[(size_t)(i+j)*D],pred&&j==n-1);
  if(pred){F h(D);for(int k=0;k<3;k++){float p;int id=top(p);tot++;if(id!=o[k].id){bad++;if(bad<6)printf("違う %d歩: %d(%.3f) %d(%.3f)\n",k,id,p,o[k].id,o[k].p);break;}dp=std::max(dp,(double)fabs(p-o[k].p));if(k==2)break;memcpy(h.data(),llama_get_embeddings_nextn_ith(x,0),4*D);dec(i+n+k,id,h.data(),true);}
   llama_memory_seq_rm(llama_get_memory(x),0,i+n,-1);tl+=now()-a;}
  i+=n;}
 printf("くらべた %d、違い %d、確率の差の最大 %.4f、自作 %.2fms (3語)  llama %.2fms\n",tot,bad,dp,tm/nt,tl/nt);
 // 1語・2語のときの時間
 for(int K:{1,2,3})for(int n:{1,2}){R.clear();for(int j=0;j<n;j++)R.push_back({P-8+j,t[j],&f[(size_t)j*E]});double a=now();for(int z=0;z<100;z++)d.run(R,0,K,0.f,o);printf("行%d 予想%d: %.2f ms\n",n,K,(now()-a)/100);}
}
