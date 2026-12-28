# 符号さがし (状態の数と段の数を変える)。段 = P*(自分の2ビット ^ q) + p、p は np ビット
import sys,numpy as np,time;sys.path.insert(0,'/home/claude/tcq');from tc import *
from statistics import NormalDist
sd,N,LL,NPB=[int(v) for v in sys.argv[1:5]];g=np.random.default_rng(sd);W=1<<LL;w=np.arange(W);prev=w>>2;own=w&3;PN=1<<NPB;NL=4*PN
par=np.array([bin(i).count('1')&1 for i in range(1<<(LL-2))],np.int64)
def idx(m):p=sum(par[prev&m[i]]<<i for i in range(NPB));return PN*(own^(par[prev&m[NPB]]+2*par[prev&m[NPB+1]]))+p
q=np.array([NormalDist().inv_cdf((i+.5)/NL) for i in range(NL)]);L0=(q*1.08).astype(np.float32)
x1=g.standard_normal((1,4096 if LL<12 else 2048)).astype(np.float32);x2=g.standard_normal((4,8192)).astype(np.float32);x3=g.standard_normal((6,16384)).astype(np.float32)
def mse(m,L,x,bl=256):T=L[idx(m)][None].astype(np.float32);e,o,s,c=encode(x,np.ones(x.shape[1],np.float32),T,1,LL,bl,1,True);return e/(x**2).sum(),s,c
def train(m,x,it=6,L=L0):
    for k in range(it):
        e,s,c=mse(m,L,x);i=idx(m);n=np.bincount(i,weights=s[0],minlength=NL);d=np.bincount(i,weights=c[0],minlength=NL);v=n/np.maximum(d,1e-9);v=np.where(d>0,v,L);L=((v-v[::-1])/2).astype(np.float32)
    return L
t0=time.time();best=[]
for k in range(N):
    m=tuple(int(v) for v in g.integers(1,1<<(LL-2),NPB+2));best.append((mse(m,L0,x1)[0],m))
best.sort();r=sorted((mse(m,L0,x2)[0],m) for _,m in best[:20]);print(f'{1<<(LL-2)}状態 {NL}段',N,'通り %.0f秒'%(time.time()-t0),flush=True)
for e,m in r[:3]:L=train(m,x2);print('  誤差 %.4f → %.4f'%(e,mse(m,L,x3)[0]),['%x'%v for v in m],flush=True)
