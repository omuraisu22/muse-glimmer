# 段の間かくを一定にした場合 (表が要らない): 値 = 幅 × (番号 - まんなか)。幅だけを決める
import sys,numpy as np,time;sys.path.insert(0,'/home/claude/tcq');from tc import *
sd,N,LL,NPB=[int(v) for v in sys.argv[1:5]];g=np.random.default_rng(sd);W=1<<LL;w=np.arange(W);prev=w>>2;own=w&3;PN=1<<NPB;NL=4*PN
par=np.array([bin(i).count('1')&1 for i in range(1<<(LL-2))],np.int64)
def idx(m):p=sum(par[prev&m[i]]<<i for i in range(NPB));return PN*(own^(par[prev&m[NPB]]+2*par[prev&m[NPB+1]]))+p
U=(np.arange(NL)-(NL-1)/2).astype(np.float32);x1=g.standard_normal((1,4096 if LL<12 else 2048)).astype(np.float32);x2=g.standard_normal((4,8192)).astype(np.float32);x3=g.standard_normal((6,16384)).astype(np.float32)
def mse(m,st,x):e,o,s,c=encode(x,np.ones(x.shape[1],np.float32),(U*st)[idx(m)][None],1,LL,256,3,False);return ((o-x)**2).sum()/(x**2).sum()
st0=4.3/NL;t0=time.time();best=[]
for k in range(N):
    m=tuple(int(v) for v in g.integers(1,1<<(LL-2),NPB+2));best.append((mse(m,st0,x1),m))
best.sort();r=sorted((mse(m,st0,x2),m) for _,m in best[:20]);print(f'{1<<(LL-2)}状態 {NL}段 等間かく',N,'通り %.0f秒'%(time.time()-t0),flush=True)
for e,m in r[:3]:
    z=[(mse(m,f/NL,x3),f) for f in(3.7,4.0,4.3,4.6,4.9,5.2)];print('  誤差 %.4f (全体の幅 %.1f)'%min(z),['%x'%v for v in m],flush=True)
