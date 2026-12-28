// 自作の形式 その2: 256行を1本の並びとして、列ごとに縦に符号を選ぶ (256状態、16段)。列の順に決めていくので、前の列の誤差を後ろの列で正確に打ち消せる
// 段 = 4*(自分の2ビット ^ q) + p。前の4行の自分のビット A1..A4, B1..B4 から: p0=B2^A4 p1=A1^A3 q0=A4^B4 q1=A1^A4 (はじめの4行は、前を0とみなす)
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <pthread.h>
#define G 256
static uint8_t LV[4][256];  // [前の状態の上2ビット u][次の状態 ns] → 段。前の状態 s = u<<6 | ns>>2、自分のビット = ns & 3
static __m512i DX[4][16];
void setcode(int p0,int p1,int q0,int q1){
  for(int u=0;u<4;u++)for(int ns=0;ns<256;ns++){int s=u<<6|ns>>2,o=ns&3;
    #define PA(m) (__builtin_popcount(s&(m))&1)
    LV[u][ns]=4*(o^(PA(q0)+2*PA(q1)))+PA(p0)+2*PA(p1);}
  for(int u=0;u<4;u++)for(int k=0;k<16;k++){int t[16];for(int i=0;i<16;i++)t[i]=LV[u][16*k+i];DX[u][k]=_mm512_loadu_si512(t);}
}
// z: 目標 (倍率で割ったもの) G 個。own: 選んだ自分のビット、lv: 段。始めの状態は0、終わりは自由
static float vit(const float*z,const float*L,uint8_t*own,uint8_t*lv,uint8_t*bp){
  float A[256] __attribute__((aligned(64))),N[256] __attribute__((aligned(64)));for(int i=0;i<256;i++)A[i]=1e30f;A[0]=0;float*a=A,*n=N;
  const __m512i rep=_mm512_set_epi32(3,3,3,3,2,2,2,2,1,1,1,1,0,0,0,0);__m512 vl=_mm512_loadu_ps(L);
  for(int t=0;t<G;t++){
    __m512 d=_mm512_sub_ps(vl,_mm512_set1_ps(z[t]));d=_mm512_mul_ps(d,d);uint8_t*b=bp+t*64;  // 1状態あたり2ビット
    for(int k=0;k<16;k++){
      __m512 c0,c1;__mmask16 m0=0,m1,m2;
      #define C(u) _mm512_add_ps(_mm512_permutexvar_ps(rep,_mm512_castps128_ps512(_mm_load_ps(a+u*64+4*k))),_mm512_permutexvar_ps(DX[u][k],d))
      __m512 x0=C(0),x1=C(1),x2=C(2),x3=C(3);m0=_mm512_cmp_ps_mask(x1,x0,_CMP_LT_OQ);m1=_mm512_cmp_ps_mask(x3,x2,_CMP_LT_OQ);c0=_mm512_min_ps(x0,x1);c1=_mm512_min_ps(x2,x3);m2=_mm512_cmp_ps_mask(c1,c0,_CMP_LT_OQ);
      _mm512_store_ps(n+16*k,_mm512_min_ps(c0,c1));uint16_t hi=m2,lo=(m0&~m2)|(m1&m2);memcpy(b+4*k,&lo,2);memcpy(b+4*k+2,&hi,2);
    }
    float*q=a;a=n;n=q;
  }
  int e=0;for(int i=1;i<256;i++)if(a[i]<a[e])e=i;float r=a[e];
  for(int t=G-1;t>=0;t--){const uint8_t*b=bp+t*64+4*(e>>4);uint16_t lo,hi;memcpy(&lo,b,2);memcpy(&hi,b+2,2);int i=e&15,u=(lo>>i&1)|(hi>>i&1)<<1;own[t]=e&3;lv[t]=LV[u][e];e=u<<6|e>>2;}
  return r;
}
typedef struct {const float*W,*F,*M,*D,*L;float*s;uint8_t*own;float*E;int64_t g0,g1;int iters;} job;
static void*run(void*p_){
  job*J=p_;const float*M=J->M,*D=J->D,*L=J->L;uint8_t bp[G*64],ow[G],lv[G];float z[G];
  float*f=aligned_alloc(64,G*256*4),*q=aligned_alloc(64,G*256*4),*bq=aligned_alloc(64,G*256*4);uint8_t*co=malloc(G*256),*bo=malloc(G*256);
  for(int64_t g=J->g0;g<J->g1;g++){
    const float*W=J->W+g*G*256,*F=J->F+g*G*256;float*s=J->s+g*G,best[G],bs[G],cur[G];char done[G];memset(done,0,G);
    for(int r=0;r<G;r++){best[r]=FLT_MAX;bs[r]=0;double a=0,b=0;for(int c=0;c<256;c++){double t=W[r*256+c]-F[r*256+c];a+=D[c]*t*t;b+=D[c];}cur[r]=s[r]>0?s[r]:sqrt(a/(b+1e-30))+1e-30f;}
    double tb=1e300;
    for(int it=0;it<J->iters;it++){
      memcpy(f,F,G*256*4);
      for(int c=0;c<256;c++){
        for(int r=0;r<G;r++)z[r]=(W[r*256+c]-f[r*256+c])/cur[r];
        vit(z,L,ow,lv,bp);const float*m=M+c*256;int l0=(c+1)&~15;
        for(int r=0;r<G;r++){float v=cur[r]*L[lv[r]];co[r*256+c]=ow[r];q[r*256+c]=L[lv[r]];__m512 e=_mm512_set1_ps(v-W[r*256+c]);float*fr=f+r*256;for(int l=l0;l<256;l+=16)_mm512_store_ps(fr+l,_mm512_fmadd_ps(e,_mm512_loadu_ps(m+l),_mm512_load_ps(fr+l)));}
      }
      // 倍率の決め直し (行ごと)。行どうしは符号でつながっているので、良くなったかどうかは128行の合計で決める
      double tot=0;float nw[G];
      for(int r=0;r<G;r++){float x[256]={0},t[256]={0};const float*qr=q+r*256,*w=W+r*256;
        for(int i=0;i<256;i++){__m512 a=_mm512_set1_ps(qr[i]),b=_mm512_set1_ps(w[i]);for(int l=i&~15;l<256;l+=16){__m512 mm=_mm512_loadu_ps(M+i*256+l);_mm512_storeu_ps(x+l,_mm512_fmadd_ps(a,mm,_mm512_loadu_ps(x+l)));_mm512_storeu_ps(t+l,_mm512_fmadd_ps(b,mm,_mm512_loadu_ps(t+l)));}}
        double a=0,b=0,c=0;for(int i=0;i<256;i++){double u=t[i]-F[r*256+i];a+=D[i]*x[i]*u;b+=(double)D[i]*x[i]*x[i];c+=D[i]*u*u;}
        nw[r]=a>0?a/(b+1e-30):cur[r];tot+=(c-a*nw[r])/(c+1e-30);}
      if(tot<tb){tb=tot;memcpy(bs,nw,sizeof bs);memcpy(bo,co,G*256);memcpy(bq,q,G*256*4);}
      memcpy(cur,nw,sizeof cur);
    }
    memcpy(s,bs,sizeof bs);memcpy(J->own+g*G*256,bo,G*256);
    for(int r=0;r<G;r++)for(int c=0;c<256;c++)J->E[(g*G+r)*256+c]=bs[r]*bq[r*256+c]-W[r*256+c];
  }
  free(f);free(q);free(bq);free(co);free(bo);return 0;
}
// W,F: R×256 (R は256の倍数)、M: 256×256 (対角1の上三角)、D: 256、L: 16段。own: 選んだ2ビット (R×256)
void enc_block3(const float*W,const float*F,int64_t R,const float*M,const float*D,const float*L,float*s,uint8_t*own,float*E,int iters,int nt){
  pthread_t th[64];job J[64];int64_t g=R/G;for(int i=0;i<nt;i++){J[i]=(job){W,F,M,D,L,s,own,E,g*i/nt,g*(i+1)/nt,iters};pthread_create(th+i,0,run,J+i);}for(int i=0;i<nt;i++)pthread_join(th[i],0);
}
// 確かめ用: H なし (行ごとの重みつきだけ) の並び。返り値: 誤差
double seq(const float*x,int64_t n,const float*L,float*o){uint8_t bp[G*64],ow[G],lv[G];double e=0;for(int64_t i=0;i+G<=n;i+=G){e+=vit(x+i,L,ow,lv,bp);if(o)for(int t=0;t<G;t++)o[i+t]=L[lv[t]];}return e;}
