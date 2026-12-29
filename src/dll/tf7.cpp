// 選んで計算する処理が、素直な計算と同じ答えになるか。速さも測る。 tf ffn.bin q2kフォルダ 層 x.bin
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using V=std::vector<float>;
static std::vector<char> rf(const std::string&p,size_t off=0,size_t n=0){FILE*f=fopen(p.c_str(),"rb");if(!f){puts(p.c_str());exit(1);}if(!n){fseek(f,0,SEEK_END);n=ftell(f);}fseek(f,off,SEEK_SET);std::vector<char>b(n);if(fread(b.data(),1,n,f)!=n)exit(2);fclose(f);return b;}
int main(int c,char**v){
 const int E=6656,F=19968,il=atoi(v[3]);const int th=c>5?atoi(v[5]):2;
 ggml_init_params p{(size_t)700<<20,nullptr,false};ggml_context*g=ggml_init(p);ggml_tensor*w[3];const char*k[3]={"gate","up","down"};
 for(int i=0;i<3;i++){std::string n="blk."+std::string(v[3])+".ffn_"+k[i]+".weight";auto b=rf(std::string(v[2])+"/"+n);w[i]=ggml_new_tensor_2d(g,i<2?GGML_TYPE_Q2_K:GGML_TYPE_Q3_K,i<2?E:F,i<2?F:E);if(ggml_nbytes(w[i])!=b.size())return 3;memcpy(w[i]->data,b.data(),b.size());ggml_set_name(w[i],n.c_str());}
 auto xb=rf(v[4]);const int nx=xb.size()/4/E;const float*X=(float*)xb.data();
 // 参照
 auto hd=rf(v[1],0,4096);uint32_t nthr=*(uint32_t*)&hd[20];float*fr=(float*)&hd[24];int K=0;float want=getenv("MUSE_FFN_KEEP")?atof(getenv("MUSE_FFN_KEEP"))/100:.06f;for(uint32_t i=0;i<nthr;i++)if(fabsf(fr[i]-want)<fabsf(fr[K]-want))K=i;
 uint32_t R=*(uint32_t*)&hd[88+16*il+4];uint64_t off=*(uint64_t*)&hd[88+16*il+8];size_t nf=4*E+6*F+16+R+nthr*(F+E+R),ms=(nf*4+(nthr+1)*R*E+4095)/4096*4096,nb=(size_t)F*E/8;auto mb=rf(v[1],off,ms);auto bits=rf(v[1],off+ms,nb);auto rows=rf(v[1],off+ms+nb,(size_t)F*E);
 float*m=(float*)mb.data(),*xin=m,*out=m+E,*sc=out+E,*tu=sc+F,*td=tu+F,*thr=td+F,*mu=thr+16,*cr=mu+E,*ts=cr+E,*bi=ts+F,*sd=bi+F,*ps=sd+F,*q=ps+R+K*(F+E+R),*mean=q,*con=q+F,*mss=con+E;const int8_t*Pm=(int8_t*)(m+nf),*Mm=Pm+(K+1)*R*E;
 static std::vector<char> fx;if(getenv("MUSE_FFN_KEEP")&&strchr(getenv("MUSE_FFN_KEEP"),'r')){const char*fn=getenv("MUSE_FFN_FIX");fx=rf(fn?std::string(fn):std::string(v[1])+".fix");const bool v2=fx[7]=='2';char*q0=fx.data()+24;uint32_t nl=*(uint32_t*)(fx.data()+8);for(uint32_t i=0;i<nl;i++){uint32_t L=*(uint32_t*)q0,r=*(uint32_t*)(q0+4);float*z=(float*)(q0+8);if((int)L==il){R=r;out=z;con=z+E;mss=con+E;if(v2)ps=mss+R;Mm=(int8_t*)(mss+(v2?2:1)*(size_t)R);if(v2)Pm=Mm+(size_t)R*E;printf("作り直した見積もり R=%u\n",R);break;}q0+=8+(2*(size_t)E+(v2?2:1)*(size_t)r)*4+(v2?2:1)*(size_t)r*E;}}const char*ks=getenv("MUSE_FFN_KEEP");float mg=ks&&strchr(ks,'g')?atof(strchr(ks,'g')+1):1.5f;std::vector<char>use(E,1);if(ks&&strchr(ks,'c')){auto cb=rf(std::string(v[1])+".cols");char*q=cb.data()+24;for(;;){uint32_t L=*(uint32_t*)q,D=*(uint32_t*)(q+4);int*ix=(int*)(q+8);float*z=(float*)(ix+D);if((int)L==il){std::fill(use.begin(),use.end(),0);for(uint32_t i=0;i<D;i++)use[ix[i]]=1;memcpy(ts,z,F*4);memcpy(bi,z+F,F*4);memcpy(sd,z+2*F,F*4);printf("列 %u\n",D);break;}q=(char*)(z+3*F);}}V gt(F),tau(F);for(int i=0;i<F;i++){float t=thr[K]/sc[i],z=t>1?t:1;for(int k=0;k<60;k++)z=t*(1+expf(-z));gt[i]=z;tau[i]=z-bi[i]-mg*sd[i];}
 ggml_tensor*x=ggml_new_tensor_2d(g,GGML_TYPE_F32,E,1);ggml_cgraph*gr=ggml_new_graph(g);ggml_tensor*ga=ggml_mul_mat(g,w[0],x),*up=ggml_mul_mat(g,w[1],x),*d=ggml_mul_mat(g,w[2],ggml_swiglu_split(g,ga,up));ggml_build_forward_expand(gr,d);
 auto r=ggml_get_type_traits(GGML_TYPE_Q2_K)->to_float;double e2=0,s2=0,e3=0;double best=1e18;V dense(E);
 for(int t=0;t<nx;t++){
  memcpy(x->data,X+(size_t)t*E,E*4);
  for(int z=0;z<(t?1:20);z++){int64_t q=ggml_time_us();ggml_graph_compute_with_ctx(g,gr,th);q=ggml_time_us()-q;if(q<best)best=q;}
  V y(E,0),gw(E);int used=0;const float*xx=X+(size_t)t*E;for(uint32_t j=0;j<R;j++){double z=0;for(int e=0;e<E;e++)z+=Pm[j*E+e]*(double)xx[e];z*=ps[j]*mss[j];for(int e=0;e<E;e++)y[e]+=z*Mm[j*E+e];}
  for(int i=0;i<F;i++){r((char*)w[0]->data+i*w[0]->nb[1],gw.data(),E);double a=0;for(int e=0;e<E;e++)a+=gw[e]*xx[e];float s=a/(1+exp(-a));if(a<gt[i])continue;double es=0,ba=0;for(int e=0;e<E;e++){int bt=((uint8_t)bits[(i/32)*(size_t)E*4+e/8*32+i%32]>>(e%8))&1;es+=!use[e]?0:(bt?1:-1)*(double)cr[e]*xx[e];ba+=mu[e]*(double)xx[e];}if(es*ts[i]+ba<tau[i])continue;used++;
   const uint8_t*R=(uint8_t*)rows.data()+(size_t)i*E,*D=R+E/2;double u=0;auto N=[&](const uint8_t*q,int e){return (e%64<32?q[e/64*32+e%64]&15:q[e/64*32+e%64-32]>>4)-8;};
   for(int e=0;e<E;e++)u+=N(R,e)*xin[e]*xx[e];float ca=(s*tu[i]*u-mean[i])*td[i];for(int e=0;e<E;e++)y[e]+=ca*N(D,e);}
  double er=0,ss=0,ed=0;for(int e=0;e<E;e++){float o=(y[e]+con[e])*out[e],a=((float*)d->data)[e];er+=(o-a)*(o-a);ss+=o*o;}
  if(t<6||t==nx-1)printf("  %d 使用%.3f 相対誤差 %.2e\n",t,used/(double)F,sqrt(er/ss));e2+=er;s2+=ss;}
 {const int N=17;ggml_tensor*x2=ggml_new_tensor_2d(g,GGML_TYPE_F32,E,N);memcpy(x2->data,X,(size_t)E*N*4);ggml_cgraph*g2=ggml_new_graph(g);ggml_tensor*d2=ggml_mul_mat(g,w[2],ggml_swiglu_split(g,ggml_mul_mat(g,w[0],x2),ggml_mul_mat(g,w[1],x2)));ggml_build_forward_expand(g2,d2);int64_t b2=1e18;for(int z=0;z<10;z++){int64_t q=ggml_time_us();ggml_graph_compute_with_ctx(g,g2,th);q=ggml_time_us()-q;if(q<b2)b2=q;}double m=0,sm=0;for(int t=0;t<N;t++){memcpy(x->data,X+(size_t)t*E,E*4);ggml_graph_compute_with_ctx(g,gr,th);for(int e=0;e<E;e++){double a=((float*)d->data)[e],b=((float*)d2->data)[t*(size_t)E+e];m+=(a-b)*(a-b);sm+=a*a;}}printf("17個まとめて %.2fms、1つずつとの差 %.2e\n",b2/1e3,sqrt(m/sm));}
 printf("層%d 全体の相対誤差 %.3e  最速 %.2fms (%dスレッド)\n",il,sqrt(e2/s2),best/1e3,th);
}
