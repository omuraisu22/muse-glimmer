# 16段・256状態の符号さがし: 段 = 4*(自分の2ビット ^ q) + p、p と q は前の4個のビットの XOR
import sys,numpy as np,time;sys.path.insert(0,'/home/claude/tcq');from tc import *
from statistics import NormalDist
g=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0);LL=10;W=1<<LL;w=np.arange(W);prev=w>>2;own=w&3
par=np.array([bin(i).count('1')&1 for i in range(1<<(LL-2))])
def idx(m):p0,p1,q0,q1=(par[prev&x] for x in m);return 4*(own^(2*q1+q0))+2*p1+p0
q=np.array([NormalDist().inv_cdf((i+.5)/16) for i in range(16)]);L0=(q*1.08).astype(np.float32)
x1=g.standard_normal((1,4096)).astype(np.float32);x2=g.standard_normal((8,8192)).astype(np.float32);x3=g.standard_normal((12,16384)).astype(np.float32)
def mse(m,L,x):T=L[idx(m)][None].astype(np.float32);e,o,s,c=encode(x,np.ones(x.shape[1],np.float32),T,1,LL,256,1,True);return e/(x**2).sum(),s,c
def train(m,x,it=8,L=L0):
    for k in range(it):
        e,s,c=mse(m,L,x);i=idx(m);n=np.bincount(i,weights=s[0],minlength=16);d=np.bincount(i,weights=c[0],minlength=16);v=n/np.maximum(d,1e-9);L=((v-v[::-1])/2).astype(np.float32)
    return L,e
t0=time.time();best=[];N=int(sys.argv[2]) if len(sys.argv)>2 else 3000
for k in range(N):
    m=tuple(int(v) for v in g.integers(1,256,4))
    if m[0]==m[1]:continue
    best.append((mse(m,L0,x1)[0],m))
best.sort();print('%d通り %.0f秒'%(N,time.time()-t0),[round(b[0],4) for b in best[:5]],'まんなか %.4f'%best[len(best)//2][0],flush=True)
r=sorted((mse(m,L0,x2)[0],m) for _,m in best[:60])
for e,m in r[:6]:L,_=train(m,x2);print('誤差 %.4f → 段を決め直して %.4f'%(e,mse(m,L,x3)[0]),['%02x'%v for v in m],np.round(L[8:],3),flush=True)
