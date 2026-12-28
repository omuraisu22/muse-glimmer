// 自作の圧縮 (トレリス V=4, L=12) を、入力どうしの関係 (H) を考えて行う。GPTQ と同じ「前の列の誤差を後ろの列で打ち消す」をしながら、16本の道を同時にのばす
// 1ブロック256個 = 64バイト + 倍率。i番目の4個 = 表[(前のバイトの下4ビット)<<8 | i番目のバイト]、始めの「前」は0
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <pthread.h>
typedef struct {const float*W,*F,*M,*D,*T;float*s;uint8_t*code;float*E;int64_t r0,r1;int iters;const float*Ng;double cost;} job;
static void*run(void*p_){
  job*J=p_;const float*M=J->M,*D=J->D,*T=J->T;double tot=0;
  float*fa=aligned_alloc(64,16*256*4),*fb=aligned_alloc(64,16*256*4);uint8_t bp[64][16];float xm[256],tm[256],x[256];uint8_t cd[64],bc[64];
  for(int64_t r=J->r0;r<J->r1;r++){
    const float*t=J->W+r*256,*F=J->F+r*256;float s=J->s[r],best=FLT_MAX,bs=0;
    if(!(s>0)){double a=0,b=0;for(int j=0;j<256;j++){double z=t[j]-F[j];a+=D[j]*z*z;b+=D[j];}s=sqrt(a/(b+1e-30))+1e-30f;}
    // tM - F (倍率の決め直し用)
    memset(tm,0,sizeof tm);for(int i=0;i<256;i++){__m512 v=_mm512_set1_ps(t[i]);for(int l=i&~15;l<256;l+=16)_mm512_storeu_ps(tm+l,_mm512_fmadd_ps(v,_mm512_loadu_ps(M+i*256+l),_mm512_loadu_ps(tm+l)));}
    for(int j=0;j<256;j++)tm[j]-=F[j];
    for(int it=0;it<J->iters;it++){
      float A[16],N[16] __attribute__((aligned(64)));for(int i=0;i<16;i++)A[i]=FLT_MAX;A[0]=0;memcpy(fa,F,1024);
      for(int g=0;g<64;g++){
        int j=4*g;const float*Mg=M+j*256+j,*d=D+j,*ng=J->Ng+(size_t)g*4096;__m512 be=_mm512_set1_ps(FLT_MAX);__m512i bu=_mm512_setzero_si512();const __m512 s2=_mm512_set1_ps(s*s);
        for(int p=0;p<16;p++)if(A[p]<FLT_MAX){
          const float*f=fa+p*256+j;float ta[4],v[4],c0=A[p];
          for(int k=0;k<4;k++){float z=-f[k];for(int i=0;i<=k;i++)z+=t[j+i]*Mg[i*256+k];ta[k]=z;c0+=d[k]*z*z;}
          for(int i=0;i<4;i++){float z=0;for(int k=i;k<4;k++)z+=Mg[i*256+k]*d[k]*ta[k];v[i]=-2*s*z;}
          const __m512 v0=_mm512_set1_ps(v[0]),v1=_mm512_set1_ps(v[1]),v2=_mm512_set1_ps(v[2]),v3=_mm512_set1_ps(v[3]),c=_mm512_set1_ps(c0);
          for(int h=0;h<16;h++){int w=p<<8|h<<4;
            __m512 z=_mm512_fmadd_ps(s2,_mm512_load_ps(ng+w),c);z=_mm512_fmadd_ps(v0,_mm512_load_ps(T+w),z);z=_mm512_fmadd_ps(v1,_mm512_load_ps(T+4096+w),z);z=_mm512_fmadd_ps(v2,_mm512_load_ps(T+8192+w),z);z=_mm512_fmadd_ps(v3,_mm512_load_ps(T+12288+w),z);
            __mmask16 m=_mm512_cmp_ps_mask(z,be,_CMP_LT_OQ);be=_mm512_mask_mov_ps(be,m,z);bu=_mm512_mask_set1_epi32(bu,m,w);}
        }
        _mm512_store_ps(N,be);int U[16];_mm512_storeu_si512(U,bu);
        for(int n=0;n<16;n++){int w=U[n]|n;const float*o=fa+(U[n]>>8)*256;float*q=fb+n*256;bp[g][n]=U[n]>>4;
          if(g<63){__m512 e[4];for(int i=0;i<4;i++)e[i]=_mm512_set1_ps(s*T[i*4096+w]-t[j+i]);
            for(int l=(j+4)&~15;l<256;l+=16){__m512 z=_mm512_load_ps(o+l);for(int i=0;i<4;i++)z=_mm512_fmadd_ps(e[i],_mm512_loadu_ps(M+(j+i)*256+l),z);_mm512_store_ps(q+l,z);}}
        }
        memcpy(A,N,64);float*q=fa;fa=fb;fb=q;
      }
      int n=0;for(int i=1;i<16;i++)if(A[i]<A[n])n=i;float cst=A[n];
      for(int g=63;g>=0;g--){cd[g]=(bp[g][n]&15)<<4|n;n=bp[g][n]>>4;}
      for(int g=0,q=0;g<64;g++){int w=q<<8|cd[g];q=cd[g]&15;for(int i=0;i<4;i++)x[4*g+i]=T[i*4096+w];}
      memset(xm,0,sizeof xm);for(int i=0;i<256;i++){__m512 v=_mm512_set1_ps(x[i]);for(int l=i&~15;l<256;l+=16)_mm512_storeu_ps(xm+l,_mm512_fmadd_ps(v,_mm512_loadu_ps(M+i*256+l),_mm512_loadu_ps(xm+l)));}
      double a=0,b=0,c=0;for(int j=0;j<256;j++){a+=(double)D[j]*xm[j]*tm[j];b+=(double)D[j]*xm[j]*xm[j];c+=(double)D[j]*tm[j]*tm[j];}
      float ns=a/(b+1e-30);double er=c-a*ns;if(ns>0&&er<best){best=er;bs=ns;memcpy(bc,cd,64);}
      if(!(ns>0)||fabsf(ns-s)<2e-3f*s)break;s=ns;
    }
    tot+=best;J->s[r]=bs;memcpy(J->code+r*64,bc,64);
    for(int g=0,q=0;g<64;g++){int w=q<<8|bc[g];q=bc[g]&15;for(int i=0;i<4;i++)J->E[r*256+4*g+i]=bs*T[i*4096+w]-t[4*g+i];}
  }
  free(fa);free(fb);J->cost=tot;return 0;
}
// W,F: R×256, M: 256×256 (対角1の上三角), D: 256, T: 4×4096
double enc_block(const float*W,const float*F,int64_t R,const float*M,const float*D,const float*T_,float*s,uint8_t*code,float*E,int iters,int nt){
  float*T=aligned_alloc(64,4*4096*4);memcpy(T,T_,4*4096*4);float*Ng=aligned_alloc(64,(size_t)64*4096*4);
  for(int g=0;g<64;g++){const float*Mg=M+4*g*257;float Q[4][4]={{0}};for(int a=0;a<4;a++)for(int b=0;b<4;b++)for(int k=(a>b?a:b);k<4;k++)Q[a][b]+=Mg[a*256+k]*Mg[b*256+k]*D[4*g+k];
    for(int w=0;w<4096;w++){float z=0;for(int a=0;a<4;a++)for(int b=0;b<4;b++)z+=Q[a][b]*T[a*4096+w]*T[b*4096+w];Ng[(size_t)g*4096+w]=z;}}
  pthread_t th[64];job J[64];double c=0;for(int i=0;i<nt;i++){J[i]=(job){W,F,M,D,T,s,code,E,R*i/nt,R*(i+1)/nt,iters,Ng,0};pthread_create(th+i,0,run,J+i);}
  for(int i=0;i<nt;i++){pthread_join(th[i],0);c+=J[i].cost;}free(T);free(Ng);return c;
}
