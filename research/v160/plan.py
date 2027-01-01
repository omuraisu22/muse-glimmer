import sys;_b=float(sys.argv[1]) if len(sys.argv)>1 else 5660;_c=int(sys.argv[2]) if len(sys.argv)>2 else 11;_o=sys.argv[3] if len(sys.argv)>3 else 'v160-plan.json';sys.argv=['x','0','1.0']
from alloc3 import *
D={1.5625:.1479,2.0625:.0754,3.125:.0219};F=np.array([.8,1.2]);w=np.array([.5,.5])
C={};base={}
for l in range(52):
    for k,t in enumerate(K):
        if t[0]=='f' and l<_c:continue
        n=N[t];c=[]
        ora=lambda d:nz(O[l,k])*d/DO[OB[l,t]]*F
        if t=='attn_k':c=[('q4_K',n*4.5/8e6,ora(.0055))]
        elif t=='attn_v':c=[('q5_K',n*5.5/8e6,ora(.0017))]
        elif t=='attn_output':c=[(r,n*r/8e6,ora(D[r])) for r in (2.0625,3.125)]
        elif t[0]=='a':c=[(r,n*r/8e6,ora(D[r])) for r in (1.5625,2.0625,3.125)]
        elif l>=12 and TY[l][k]==16:c=[('keep',n*66/256/1e6,nz(V[l,k])),(1.5625,n*1.5625/8e6,nz(V[l,k])*D[1.5625]/.0754*1.15),(3.125,n*3.125/8e6,nz(V[l,k])*D[3.125]/.0754*1.1)]
        else:c=[(r,n*r/8e6,ora(D[r])) for r in D]+([('keep',n*BY[TY[l][k]]/256/1e6,nz(V[l,k]))] if l>=12 else [])
        C[l,k]=c;base[l,k]=nz(V[l,k])
lo,hi=1e-9,1
for _ in range(60):
    m=(lo*hi)**.5;o={q:min(v,key=lambda z:z[2]@w+m*z[1]) for q,v in C.items()}
    if sum(z[1] for z in o.values())>_b:lo=m
    else:hi=m
fix=sum(nz(V[l,k]) for l in range(_c) for k in range(3))
print('GPU %.0fMB  見積もり 日本語 %.3f 英語・コード %.3f'%(sum(z[1] for z in o.values()),*(fix+sum(z[2] for z in o.values()))))
g=lambda l:0 if l<11 else 1 if l<20 else 2 if l<31 else 3 if l<42 else 4
import collections
for gg in range(5):
    r=collections.defaultdict(collections.Counter)
    for (l,k),z in o.items():
        if g(l)==gg:r[K[k]][str(z[0])]+=1
    print(['0-10','11-19','20-30','31-41','42-51'][gg],{t:dict(v) for t,v in r.items()})
P={f'blk.{l}.{K[k]}.weight':z[0] for (l,k),z in o.items()}
n=sum(N[K[k]] for (l,k),z in o.items() if z[0]!='keep');print('作り直す重み %.1fG個 (全体の %.0f%%)'%(n/1e9,100*n/(52*sum(N.values()))))
json.dump(P,open(_o,'w'),indent=0)
