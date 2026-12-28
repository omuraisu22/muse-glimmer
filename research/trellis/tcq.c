// 自作の圧縮 (トレリス符号): 1個あたり2ビットのまま、となりのビットも使って値を決めることで、候補の数を増やす
// 窓 (Lビット) が表 T[2^L][V] の番号になる。1歩ごとに 2*V ビット進み、V個の重みが出る。ブロックの終わりは始めにつながる (輪)
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#define K 2
typedef struct {int V,L,S,B,W;float*T;} code;  // S: 状態の数, B: 1歩の枝の数, W: 窓の数
static inline float hmin(__m512 v){return _mm512_reduce_min_ps(v);}
// x: 重み÷倍率, h: 重要度, n: 個数 (V の倍数)。s0>=0 なら始めと終わりの状態を s0 に固定。答え: 使った窓の番号
static float viterbi(const code*c,const float*x,const float*h,int n,int s0,uint16_t*win,int*end,float*buf,uint8_t*bp){
  const int V=c->V,S=c->S,B=c->B,W=c->W,st=n/V,kv=K*V;float*A=buf,*N=buf+S,*D=buf+2*S;
  if(s0<0)memset(A,0,S*4);else{for(int i=0;i<S;i++)A[i]=1e30f;A[s0]=0;}
  for(int t=0;t<st;t++){
    const float*xt=x+t*V,*ht=h+t*V;
    __m512 vx=_mm512_set1_ps(xt[0]),vh=_mm512_set1_ps(ht[0]);
    for(int w=0;w<W;w+=16){__m512 d=_mm512_sub_ps(_mm512_load_ps(c->T+w),vx);_mm512_store_ps(D+w,_mm512_mul_ps(_mm512_mul_ps(d,d),vh));}
    for(int v=1;v<V;v++){vx=_mm512_set1_ps(xt[v]);vh=_mm512_set1_ps(ht[v]);
      for(int w=0;w<W;w+=16){__m512 d=_mm512_sub_ps(_mm512_load_ps(c->T+v*W+w),vx);_mm512_store_ps(D+w,_mm512_fmadd_ps(_mm512_mul_ps(d,d),vh,_mm512_load_ps(D+w)));}}
    // 窓 = (u << log2(S)) | ns。前の状態 = 窓 >> kv
    uint8_t*b=bp+(size_t)t*S;
    if(S>=16){
      __m512i rep=kv==2?_mm512_set_epi32(3,3,3,3,2,2,2,2,1,1,1,1,0,0,0,0):_mm512_setzero_si512();
      for(int ns=0;ns<S;ns+=16){
        __m512 best=_mm512_set1_ps(FLT_MAX);__m512i bu=_mm512_setzero_si512();
        for(int u=0;u<B;u++){
          int w=u*S+ns,p=w>>kv;__m512 a;
          if(kv==2)a=_mm512_permutexvar_ps(rep,_mm512_castps128_ps512(_mm_loadu_ps(A+p)));else a=_mm512_set1_ps(A[p]);
          __m512 z=_mm512_add_ps(a,_mm512_load_ps(D+w));__mmask16 m=_mm512_cmp_ps_mask(z,best,_CMP_LT_OQ);best=_mm512_mask_mov_ps(best,m,z);bu=_mm512_mask_set1_epi32(bu,m,u);
        }
        _mm512_store_ps(N+ns,best);_mm_storeu_si128((__m128i*)(b+ns),_mm512_cvtepi32_epi8(bu));
      }
    }else for(int ns=0;ns<S;ns++){float e=FLT_MAX;int bu=0;for(int u=0;u<B;u++){int w=u*S+ns;float z=A[w>>kv]+D[w];if(z<e){e=z;bu=u;}}N[ns]=e;b[ns]=bu;}
    float*q=A;A=N;N=q;
  }
  int e=s0;if(s0<0){float m=FLT_MAX;for(int i=0;i<S;i++)if(A[i]<m){m=A[i];e=i;}}
  float r=A[e];*end=e;
  for(int t=st-1;t>=0;t--){int w=bp[(size_t)t*S+e]*S+e;win[t]=w;e=w>>kv;}
  return r;
}
// w: R×C の重み, h: 列ごとの重要度, bl: ブロックの長さ, o: 戻した値, 返り値: 誤差の合計 (h の重みつき)。cnt/sum があれば表の作り直し用に集計
double encode(const float*w,const float*h,int64_t R,int64_t C,int bl,int V,int L,const float*T_,float*o,float*sc,int iters,double*sum,double*cnt){
  code c={V,L,1<<(L-K*V),1<<(K*V),1<<L,0};c.T=aligned_alloc(64,(size_t)c.W*V*4);memcpy(c.T,T_,(size_t)c.W*V*4);double tot=0;
  float*buf=aligned_alloc(64,(2*c.S+c.W+64)*4);uint8_t*bp=aligned_alloc(64,(size_t)(bl/V+1)*c.S+64);uint16_t win[4096],bw[4096];float x[4096],hn[4096];
  for(int64_t r=0;r<R;r++)for(int64_t b=0;b<C;b+=bl){
    const float*q=w+r*C+b,*hh=h+b;double e2=0,hs=0;for(int i=0;i<bl;i++){e2+=(double)hh[i]*q[i]*q[i];hs+=hh[i];}
    float d=sc&&sc[r*(C/bl)+b/bl]>0?sc[r*(C/bl)+b/bl]:sqrt(e2/(hs+1e-30))+1e-30f,best=FLT_MAX,bd=d;
    for(int it=0;it<iters;it++){
      for(int i=0;i<bl;i++){x[i]=q[i]/d;hn[i]=hh[i];}
      int e;viterbi(&c,x,hn,bl,-1,win,&e,buf,bp);viterbi(&c,x,hn,bl,e,win,&e,buf,bp);
      double a=0,g=0;for(int t=0;t<bl/V;t++)for(int v=0;v<V;v++){float z=c.T[v*c.W+win[t]];int i=t*V+v;a+=(double)hh[i]*z*q[i];g+=(double)hh[i]*z*z;}
      float nd=g>0?a/g:d;double er=e2-(g>0?a*a/g:0);
      if(er<best){best=er;bd=nd;memcpy(bw,win,sizeof(uint16_t)*bl/V);}
      if(fabsf(nd-d)<1e-4f*d)break;d=nd;
    }
    tot+=best;if(sc)sc[r*(C/bl)+b/bl]=bd;
    for(int t=0;t<bl/V;t++)for(int v=0;v<V;v++){int i=t*V+v;float z=c.T[v*c.W+bw[t]];if(o)o[r*C+b+i]=z*bd;if(sum){double ww=hh[i]*(double)bd*bd;sum[v*c.W+bw[t]]+=ww*(q[i]/bd);cnt[v*c.W+bw[t]]+=ww;}}
  }
  free(c.T);free(buf);free(bp);return tot;
}
