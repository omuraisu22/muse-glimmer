// CPU の計算 (0〜10層の FFN と単語選び) だけを、記録した入力で再生する。
// 使い方: muse-replay.exe モデル.gguf 入力の記録 CPUの.dll 休み(us,層の間) 休み(us,1語ごと) くり返し 答えのファイル(書く/くらべる) [温める]
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <map>
static double now(){return ggml_time_us()/1000.0;}
static void spin(double ms){double t=now()+ms;while(now()<t)YieldProcessor();}
int main(int c,char**v){
 if(c<8)return 1;
 ggml_time_init();
 HMODULE hd=LoadLibraryExA(v[3],0,LOAD_WITH_ALTERED_SEARCH_PATH);if(!hd){printf("DLL を読めない %lu\n",GetLastError());return 2;}
 auto init=(ggml_backend_reg_t(*)())GetProcAddress(hd,"ggml_backend_init");if(!init){printf("init なし\n");return 2;}
 ggml_backend_reg_t reg=init();ggml_backend_t be=ggml_backend_dev_init(ggml_backend_reg_dev_get(reg,0),nullptr);
 auto warmf=(void(*)(int,int,int))ggml_backend_reg_get_proc_address(reg,"muse_warm");int RW=getenv("RW")?atoi(getenv("RW")):0,KB=getenv("RK")?atoi(getenv("RK")):0;double wt=0;int wn=0;
 int T=getenv("RT")?atoi(getenv("RT")):14;
 auto set=(ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(reg,"ggml_backend_set_n_threads");set(be,T);
 auto npool=(ggml_threadpool*(*)(ggml_threadpool_params*))ggml_backend_reg_get_proc_address(reg,"ggml_threadpool_new");
 auto spool=(void(*)(ggml_backend_t,ggml_threadpool*))ggml_backend_reg_get_proc_address(reg,"ggml_backend_cpu_set_threadpool");
 ggml_threadpool_params tp;ggml_threadpool_params_init(&tp,T);tp.prio=(ggml_sched_priority)2;tp.poll=100;if(npool&&spool)spool(be,npool(&tp));
 ggml_context*mc=nullptr;gguf_init_params gp={true,&mc};gguf_context*g=gguf_init_from_file(v[1],gp);if(!g)return 3;
 HANDLE f=CreateFileA(v[1],GENERIC_READ,FILE_SHARE_READ,0,OPEN_EXISTING,0,0),m=CreateFileMappingA(f,0,PAGE_READONLY,0,0,0);const char*base=(const char*)MapViewOfFile(m,FILE_MAP_READ,0,0,0);
 auto W=[&](std::string n){ggml_tensor*t=ggml_get_tensor(mc,n.c_str());if(!t)return t;t->data=(void*)(base+gguf_get_data_offset(g)+gguf_get_tensor_offset(g,gguf_find_tensor(g,n.c_str())));return t;};
 const int E=6656;std::map<int,std::vector<std::vector<float>>>X;
 {FILE*d=fopen(v[2],"rb");if(!d)return 4;int k;while(fread(&k,4,1,d)==1){std::vector<float>x(E);if(fread(x.data(),4,E,d)!=(size_t)E)break;X[k].push_back(x);}fclose(d);}
 size_t N=1e9;for(auto&x:X)N=std::min(N,x.second.size());printf("記録 %zu層 x %zu語、%dスレッド\n",X.size(),N,T);
 ggml_init_params ip={(size_t)64<<20,nullptr,false};ggml_context*cx=ggml_init(ip);
 struct L{int k;ggml_tensor*x,*y;ggml_cgraph*g;};std::vector<L>G;
 for(auto&z:X){L l;l.k=z.first;l.x=ggml_new_tensor_2d(cx,GGML_TYPE_F32,E,1);
  if(l.k<63){std::string p="blk."+std::to_string(l.k)+".ffn_";auto*a=ggml_mul_mat(cx,W(p+"gate.weight"),l.x),*b=ggml_mul_mat(cx,W(p+"up.weight"),l.x);l.y=ggml_mul_mat(cx,W(p+"down.weight"),ggml_swiglu_split(cx,a,b));}
  else l.y=ggml_mul_mat(cx,W("output.weight"),l.x);
  l.g=ggml_new_graph(cx);ggml_build_forward_expand(l.g,l.y);
  // 計算の順番を、本物と同じ gate, up, swiglu, down にする
  G.push_back(l);}
 double gap=atof(v[4])/1000,idle=atof(v[5])/1000;int rep=atoi(v[6]);bool warm=c>8&&atoi(v[8]);
 std::vector<float>big;if(warm)big.assign(64<<20,1.f);size_t bp=0;volatile float sk=0;
 auto rest=[&](double ms){if(!warm){spin(ms);return;}double t=now()+ms;while(now()<t){float s=0;for(int i=0;i<4096;i+=16)s+=big[bp+i];sk=s;bp=(bp+4096)%(64u<<20);}};
 std::map<int,std::vector<double>>tm;std::vector<float>ref;FILE*rf=fopen(v[7],"rb");size_t rn=0;if(rf){fseek(rf,0,SEEK_END);rn=ftell(rf)/4;rewind(rf);ref.resize(rn);if(fread(ref.data(),4,rn,rf)!=rn)rn=0;fclose(rf);}
 std::vector<float>out;double e2=0,n2=0,mxe=0,hb=0,hs=0;size_t at=0;int same=0,tot=0,big1=0,big5=0,big20=0;double tvs=0,los=0;
 for(int r=0;r<rep;r++)for(size_t i=0;i<N;i++){rest(idle);for(auto&l:G){memcpy(l.x->data,X[l.k][i].data(),E*4);{double t0=now();if(warmf&&((RW&1&&l.k<63)||(RW&2&&l.k==63))){warmf(l.k==63?-1:l.k,T,l.k==63?0:KB);if(l.k<63){wt+=now()-t0;wn++;}}double u=gap-(now()-t0);if(u>0)rest(u);}double t=now();ggml_backend_graph_compute(be,l.g);t=now()-t;if(r||rep==1||i>=20)tm[l.k].push_back(t);
   if(r==0){const float*y=(const float*)l.y->data;size_t n=ggml_nelements(l.y);if(l.k==63){std::vector<std::pair<float,int>>q(n);if(!rn)for(size_t z=0;z<n;z++)q[z]={-y[z],(int)z};int b=std::max_element(y,y+n)-y;float fb=(float)b;const float ks=0.1961161345243454f,cp=20.f;auto lg=[&](float u){return cp*tanhf(u*ks/cp);};
     if(rn){tot++;same+=ref[at]==fb;at++;double P=0,bad=0,sh=0;for(int z=0;z<256;z++){float id=ref[at+2*z],va=ref[at+2*z+1];double p=exp(lg(va)-lg(ref[at+1]));P+=p;double d=fabs(lg(y[(int)id])-lg(va));if(d>0.02)bad+=p;sh+=p*d;}at+=512;hb+=bad/P;hs+=sh/P;
      {size_t a0=at-512;float ym=y[b];double S=0;for(size_t z=0;z<n;z++)if(lg(y[z])>lg(ym)-30)S+=exp(lg(y[z])-lg(ym));double tv=0,lost=0;for(int z=0;z<256;z++){double pr=exp(lg(ref[a0+2*z+1])-lg(ref[a0+1]))/P,pn=exp(lg(y[(int)ref[a0+2*z]])-lg(ym))/S;tv+=fabs(pr-pn);if(pn<pr*.05)lost+=pr;}tvs+=tv/2;big1+=tv/2>.01;big5+=tv/2>.05;big20+=tv/2>.2;los+=lost;}}
     else{out.push_back(fb);std::partial_sort(q.begin(),q.begin()+256,q.end());for(int z=0;z<256;z++){out.push_back((float)q[z].second);out.push_back(-q[z].first);}}}else{if(rn){for(size_t z=0;z<n;z++){double d=y[z]-ref[at+z];e2+=d*d;n2+=(double)ref[at+z]*ref[at+z];mxe=std::max(mxe,fabs(d));}at+=n;}else out.insert(out.end(),y,y+n);}}}}
 double sum=0;int nl=0;for(auto&t:tm){auto&a=t.second;double s=0;for(double x:a)s+=x;s/=a.size();std::sort(a.begin(),a.end());if(t.first==63)printf("単語選び 平均 %.3f 中央 %.3f ms\n",s,a[a.size()/2]);else{printf("%d:%.2f ",t.first,s);sum+=s;nl++;}}
 if(wn)printf("温める時間 %.3f ms\n",wt/wn);
 printf("\nFFN 1層の平均 %.3f ms (合計 %.2f)\n",sum/nl,sum);
 if(rn)printf("答えのちがい %.5f (最大 %.4f)、単語 %d/%d 同じ、正確に計算されなかった確率 %.5f%% 値のずれ %.5f\n",sqrt(e2/n2),mxe,same,tot,100*hb/std::max(1,tot),hs/std::max(1,tot));else{FILE*o=fopen(v[7],"wb");fwrite(out.data(),4,out.size(),o);fclose(o);printf("答えを記録しました\n");}
 if(tot)printf("確率の変化 平均 %.3f%% | 1%%より大きい語 %.2f%%、5%% %.2f%%、20%% %.3f%% | 消えた確率 %.4f%%\n",100*tvs/tot,100.*big1/tot,100.*big5/tot,100.*big20/tot,100*los/tot);
 return 0;}
