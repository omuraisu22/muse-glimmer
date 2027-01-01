// 符号の誤差を調べる。窓 L ビット、1個ごとに k[i%2] ビット進む。窓の番号 → 値の表 T は外から渡す
// gcc -O3 -march=native -fopenmp -shared -fPIC code.c -o code.so
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <float.h>
// x: n本 × len。T[2]: 偶数番目・奇数番目の表 (2^L)。ring: 1 なら輪 (終わりのビットが始めの状態になる)。返り値: 2乗誤差の合計。idx: 選んだ窓 (なければ NULL)
double enc(const float*x,int n,int len,const float*T0,const float*T1,int L,int k0,int k1,int ring,uint16_t*idx){
  double tot=0;
  #pragma omp parallel reduction(+:tot)
  {
    const int W=1<<L;float*a=malloc(W*4),*b=malloc(W*4);uint8_t*bp=malloc((size_t)W*len);int*path=malloc(len*4);
    #pragma omp for schedule(dynamic)
    for(int q=0;q<n;q++){
      const float*v=x+(size_t)q*len;int start=-1;double best=1e30;int fin=0;
      for(int pass=0;pass<(ring?2:1);pass++){
        // 状態 = 直前までの (L-k) ビット。次が k ビットのとき、窓 = 状態<<k | 新しいビット。a[窓] は、その窓で終わる道の費用
        // 前の窓 p から、次の窓 w=(p<<k | u) & (W-1)
        const int kf=k0;
        for(int w=0;w<W;w++){const int s=w>>kf;float c=0;if(!ring)c=s==0?0:1e30f;else if(pass)c=(s==(start&((W>>kf)-1)))?0:1e30f;const float d=v[0]-T0[w];a[w]=c+d*d;}
        for(int i=1;i<len;i++){
          const int k=i&1?k1:k0;const float*T=i&1?T1:T0;const int S=W>>k,B=1<<k;uint8_t*r=bp+(size_t)i*W;const float xi=v[i];
          // 前の窓 p の下 (L-k) ビットが s。p = h<<(L-k) | s、h は 0..2^k-1
          static __thread float ms[65536];static __thread uint8_t mh[65536];
          for(int s=0;s<S;s++){ms[s]=a[s];mh[s]=0;}
          for(int h=1;h<B;h++){const float*ah=a+(size_t)h*S;for(int s=0;s<S;s++){const int c=ah[s]<ms[s];ms[s]=c?ah[s]:ms[s];mh[s]=c?h:mh[s];}}
          for(int s=0;s<S;s++)for(int u=0;u<B;u++){const int w=s<<k|u;const float d=xi-T[w];b[w]=ms[s]+d*d;r[w]=mh[s];}
          float*t=a;a=b;b=t;
        }
        // 輪のとき: 終わりの状態が、始めの状態と合うものだけ
        float m=FLT_MAX;int e=0;
        for(int w=0;w<W;w++){if(ring&&pass&&(w&((W>>kf)-1))!=(start&((W>>kf)-1)))continue;if(a[w]<m){m=a[w];e=w;}}
        best=m;fin=e;
        if(ring&&!pass)start=e&((W>>kf)-1);
      }
      tot+=best;
      if(idx){int w=fin;for(int i=len-1;i>=0;i--){idx[(size_t)q*len+i]=w;if(i){const int k=i&1?k1:k0;const int s=w>>k;w=(int)bp[(size_t)i*W+w]<<(L-k)|s;}}}
    }
    free(a);free(b);free(bp);free(path);
  }
  return tot;
}
