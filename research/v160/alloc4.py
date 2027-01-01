import sys;sys.argv=['x','0',sys.argv[1] if len(sys.argv)>1 else '.6']
from alloc3 import *
w=np.array([.5,.5]);a=sum(nz(V[l,k]) for l in range(52) for k in range(3))
FM={'今ある計算だけ (2.06bit のトレリス + ふつうの 3〜5bit)':{2.0625:.0754,3.0625:.033,3.4375:.024,4.25:.0095,5.5:.0017},'1.56bit と重ねがけも作る':NEW}
for nm,F in FM.items():
    for mb in (1100,1200,1297,1400):
        C={(l,k):[(r,N[K[k]]*r/8e6,nz(O[l,k])*F[r]/DO[OB[l,K[k]]]*np.array([JC,1])) for r in F] for l in range(52) for k in range(3,8)};lo,hi=1e-9,1
        for _ in range(60):
            m=(lo*hi)**.5;o={q:min(v,key=lambda z:z[2]@w+m*z[1]) for q,v in C.items()}
            if sum(z[1] for z in o.values())>mb:lo=m
            else:hi=m
        print(nm,f'{sum(z[1] for z in o.values()):.0f}MB → 日本語 %.3f 英語・コード %.3f'%tuple(a+sum(z[2] for z in o.values())),{t:round(float(np.mean([o[l,k][0] for l in range(52)])),2) for k,t in enumerate(K) if k>2})
