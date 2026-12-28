# 少ない XOR で済む符号さがし (256状態、16段)。始めの状態0で128個ごとに区切ったときの誤差も見る
import sys,numpy as np,time,itertools;sys.path.insert(0,'/home/claude/tcq');from tc import *
from statistics import NormalDist
sd,N,wt=[int(v) for v in sys.argv[1:4]];g=np.random.default_rng(sd);LL=10;W=1<<LL;w=np.arange(W);prev=w>>2;own=w&3;par=np.array([bin(i).count('1')&1 for i in range(256)],np.int64)
def idx(m):return 4*(own^(par[prev&m[2]]+2*par[prev&m[3]]))+par[prev&m[0]]+2*par[prev&m[1]]
q=np.array([NormalDist().inv_cdf((i+.5)/16) for i in range(16)]);L0=(q*1.08).astype(np.float32)
x1=g.standard_normal((1,4096)).astype(np.float32);x2=g.standard_normal((4,8192)).astype(np.float32);x3=g.standard_normal((16,16384)).astype(np.float32)
def mse(m,L,x,bl=256):e,o,s,c=encode(x,np.ones(x.shape[1],np.float32),L[idx(m)][None].astype(np.float32),1,LL,bl,1,True);return e/(x**2).sum(),s,c
def train(m,x,it=8,L=L0):
    for k in range(it):
        e,s,c=mse(m,L,x);i=idx(m);n=np.bincount(i,weights=s[0],minlength=16);d=np.bincount(i,weights=c[0],minlength=16);v=n/np.maximum(d,1e-9);L=((v-v[::-1])/2).astype(np.float32)
    return L
pool=[v for v in range(1,256) if bin(v).count('1')<=wt];best=[]
for k in range(N):
    m=tuple(int(v) for v in g.choice(pool,4));best.append((mse(m,L0,x1)[0],m))
best.sort();r=sorted((mse(m,L0,x2)[0],m) for _,m in best[:40]);f=[]
for e,m in r[:8]:L=train(m,x2);f.append((mse(m,L,x3)[0],m,L))
f.sort(key=lambda a:a[0]);print(f'XOR {wt}個まで {N}通り')
for e,m,L in f[:3]:print('  %.4f'%e,['%02x'%v for v in m],np.round(L[8:],3).tolist(),flush=True)
np.save(f'code_w{wt}_{sd}.npy',np.array([*f[0][1],*(f[0][2]*1e6)],np.float64))
