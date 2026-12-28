// 1個ずつ進むトレリス (Ungerboeck の符号): 値 = 段[4b + 2a + p]。p は、前の p と a から決まる (状態 nu ビット)
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
// x: 並び n 個 (倍率で割ったもの)、L: 8段、始めの状態は0。idx: 選んだ段の番号。返り値: 誤差の合計
double vit(const float*x,int n,int nu,int h0,int h1,const float*L,uint8_t*idx){
  const int S=1<<nu,H0=h0>>1,H1=h1>>1;float*A=aligned_alloc(64,S*4+64),*N=aligned_alloc(64,S*4+64);uint8_t*bp=malloc((size_t)n*S);  // bp: 前の状態の番号の選び (0/1) と a
  // 次の状態 ns へ来る前の状態は2つ (a=0,1)。前向きに表を作る
  int*pr=malloc(S*2*4),*cn=calloc(S,4);uint8_t*pa=malloc(S*2);
  for(int s=0;s<S;s++)for(int a=0;a<2;a++){int p=s&1,ns=(s>>1)^(p?H0:0)^(a?H1:0);int k=cn[ns]++;pr[2*ns+k]=s;pa[2*ns+k]=a;}
  for(int i=0;i<S;i++)A[i]=1e30f;A[0]=0;uint8_t(*bb)[4]=malloc(n*4);
  for(int t=0;t<n;t++){
    float d[4];for(int z=0;z<4;z++){float e0=x[t]-L[z],e1=x[t]-L[z+4];e0*=e0;e1*=e1;d[z]=e0<=e1?e0:e1;bb[t][z]=e0<=e1?0:1;}
    uint8_t*b=bp+(size_t)t*S;
    for(int ns=0;ns<S;ns++){int s0=pr[2*ns],s1=pr[2*ns+1];float c0=A[s0]+d[2*pa[2*ns]+(s0&1)],c1=A[s1]+d[2*pa[2*ns+1]+(s1&1)];int k=c1<c0;N[ns]=k?c1:c0;b[ns]=k;}
    float*q=A;A=N;N=q;
  }
  int e=0;for(int i=1;i<S;i++)if(A[i]<A[e])e=i;double r=A[e];
  for(int t=n-1;t>=0;t--){int k=bp[(size_t)t*S+e],s=pr[2*e+k],z=2*pa[2*e+k]+(s&1);idx[t]=4*bb[t][z]+z;e=s;}
  free(A);free(N);free(bp);free(pr);free(cn);free(pa);free(bb);return r;
}
