# ビットの XOR だけで段が決まる符号をさがす。窓 L ビット、行ごとに k0/k1 ビット進む、段は 2^B 個
import sys,numpy as np,time
from sim import *
from statistics import NormalDist
L,k0,k1,B,N,taps,seed=[int(v) for v in sys.argv[1:8]]
g=np.random.default_rng(seed);W=1<<L;w=np.arange(W)
par=np.array([bin(i).count('1')&1 for i in range(65536)],np.uint8)
q=np.array([NormalDist().inv_cdf((i+.5)/2**B) for i in range(2**B)])
def table(ms,k):  # ms: 上位 k 個は own^f(前)、残りは f(前)
    i=np.zeros(W,np.int64)
    for j in range(B):
        hi=j>=B-k;v=par[w&ms[j]]
        if hi:v=v^((w>>(j-(B-k)))&1)
        i+=v.astype(np.int64)<<j
    return i
def rnd(k):
    h=L-k;out=[]
    for j in range(B):
        n=int(g.integers(1,taps+1));b=g.choice(h,min(n,h),replace=False)
        m=0
        for z in b:m|=1<<int(z+k)
        out.append(m)
    # いちばん古い k ビットは、下のほうの段を決めるのに必ず使う
    for z in range(k):
        if not any(o>>(L-1-z)&1 for o in out):out[int(g.integers(0,max(1,B-k)))]|=1<<(L-1-z)
    return tuple(out)
X=[g.standard_normal((n,256)).astype(np.float32) for n in (8,32,96)]
def train(i0,i1,x,it,S0,S1):
    for _ in range(it):
        e,o=enc(x,S0[i0].astype(np.float32),S1[i1].astype(np.float32),L,k0,k1,0,True)
        for z,(i,S) in enumerate(((i0,0),(i1,1))):
            a=i[o[:,z::2]].ravel();v=x[:,z::2].ravel()
            n=np.bincount(a,v,2**B);d=np.bincount(a,minlength=2**B);t=n/np.maximum(d,1);t=np.sort((t-t[::-1])/2)
            if S==0:S0=t
            else:S1=t
        if k0==k1:
            S0=S1=(S0+S1)/2
    return S0,S1
t=time.time();R=[]
S=q*1.05
for c in range(N):
    m0=rnd(k0);m1=m0 if k0==k1 else rnd(k1)
    i0,i1=table(m0,k0),table(m1,k1)
    R.append((enc(X[0],S[i0].astype(np.float32),S[i1].astype(np.float32),L,k0,k1,0)[0],m0,m1))
R.sort(key=lambda a:a[0]);R=R[:max(12,N//12)]
R2=[]
for _,m0,m1 in R:
    i0,i1=table(m0,k0),table(m1,k1);R2.append((enc(X[1],S[i0].astype(np.float32),S[i1].astype(np.float32),L,k0,k1,0)[0],m0,m1))
R2.sort(key=lambda a:a[0]);F=[]
for _,m0,m1 in R2[:4]:
    i0,i1=table(m0,k0),table(m1,k1);S0,S1=train(i0,i1,X[2],6,S,S)
    Y=g.standard_normal((96,256)).astype(np.float32);F.append((enc(Y,S0[i0].astype(np.float32),S1[i1].astype(np.float32),L,k0,k1,0)[0],m0,m1,S0,S1))
F.sort(key=lambda a:a[0]);e,m0,m1,S0,S1=F[0];b=(k0+k1)/2
print('窓%d 状態%d bit%.1f 段%d XOR%dまで: 誤差 %.4f (下限との差 %.2f dB) %.0f秒 %s %s'%(L,2**(L-max(k0,k1)),b,2**B,taps,e,10*np.log10(e/4**-b),time.time()-t,['%x'%m for m in m0],['%x'%m for m in m1]),np.round(S0[2**(B-1):],3).tolist(),np.round(S1[2**(B-1):],3).tolist(),flush=True)
