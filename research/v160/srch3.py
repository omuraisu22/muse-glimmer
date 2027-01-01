# 状態の数を固定 (前の M ビット)。偶数行は窓 M+1、奇数行は M+2 ビット (1.5bit)、または全部 M+2 (2bit)
import sys,numpy as np,time
from sim import *
from statistics import NormalDist
M,k0,N,taps,seed,B=[int(v) for v in sys.argv[1:7]];k1=2;L=M+2
g=np.random.default_rng(seed);W=1<<L;w=np.arange(W)
par=np.array([bin(i).count('1')&1 for i in range(65536)],np.uint8)
q=np.array([NormalDist().inv_cdf((i+.5)/2**B) for i in range(2**B)])
def table(ms,k):
    i=np.zeros(W,np.int64);x=w&((1<<(M+k))-1)
    for j in range(B):
        v=par[x&ms[j]]
        if j>=B-k:v=v^((x>>(j-(B-k)))&1)
        i+=v.astype(np.int64)<<j
    return i
def rnd(k):
    out=[]
    for j in range(B):
        n=int(g.integers(1,taps+1));m=0
        for z in g.choice(M,min(n,M),replace=False):m|=1<<int(z+k)
        out.append(m)
    # 次の行で捨てられる古いビットを、下の段で必ず使う
    for z in range(2):
        b=1<<(M+k-1-z)
        if not any(o&b for o in out):out[int(g.integers(0,B-k))]|=b
    return tuple(out)
X=[g.standard_normal((n,256)).astype(np.float32) for n in (8,48,128)]
f=lambda S,i:S[i].astype(np.float32)
# enc は窓 L の決まった長さで動くので、偶数行 (k=1) の窓は上の1ビットが余る。余りは「前の前」のビットで、段には使わない
def run(x,S0,i0,S1,i1,idx=False):return enc(x,f(S0,i0),f(S1,i1),L,k0,k1,0,idx)
def train(i0,i1,x,it):
    S0=S1=q*1.05
    for _ in range(it):
        e,o=run(x,S0,i0,S1,i1,True)
        for z,i in ((0,i0),(1,i1)):
            a=i[o[:,z::2]].ravel();v=x[:,z::2].ravel();n=np.bincount(a,v,2**B);d=np.bincount(a,minlength=2**B);t=n/np.maximum(d,1);t=np.sort((t-t[::-1])/2)
            if z==0:S0=t
            else:S1=t
        if k0==k1 or ONE:S0=S1=(S0+S1)/2
    return S0,S1
ONE=len(sys.argv)>7
t=time.time();R=[];S=q*1.05
for c in range(N):
    m0=rnd(k0);m1=m0 if k0==k1 else rnd(k1);i0,i1=table(m0,k0),table(m1,k1);R.append((run(X[0],S,i0,S,i1)[0],m0,m1))
R.sort(key=lambda a:a[0]);R2=[]
for _,m0,m1 in R[:max(12,N//12)]:i0,i1=table(m0,k0),table(m1,k1);R2.append((run(X[1],S,i0,S,i1)[0],m0,m1))
R2.sort(key=lambda a:a[0]);F=[];Y=g.standard_normal((256,256)).astype(np.float32)
for _,m0,m1 in R2[:5]:i0,i1=table(m0,k0),table(m1,k1);S0,S1=train(i0,i1,X[2],6);F.append((run(Y,S0,i0,S1,i1)[0],m0,m1,S0,S1))
F.sort(key=lambda a:a[0]);e,m0,m1,S0,S1=F[0];b=(k0+k1)/2
print('段%d 前%dビット bit%.1f XOR%dまで: 誤差 %.4f (%.2f dB) %.0f秒 %s %s'%(2**B,M,b,taps,e,10*np.log10(e/4**-b),time.time()-t,['%x'%m for m in m0],['%x'%m for m in m1]),np.round(S0[2**(B-1):],4).tolist(),np.round(S1[2**(B-1):],4).tolist(),flush=True)
