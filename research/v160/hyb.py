import sys;sys.argv=['x','0','1.0']
from alloc3 import *
ob=lambda l,t:N[t]*OB[l,t]/8e6
vb=lambda l,k:N[K[k]]*BY[TY[l][k]]/256/1e6
take=[];est=np.zeros(2);mb=0
for l in range(52):
    for k,t in enumerate(K):
        a,b=nz(V[l,k]),nz(O[l,k]);o=t[0]=='a' or (l>=12 and b.mean()<a.mean())
        if o:take.append(f'blk.{l}.{t}.weight')
        est+=b if o else a
        if not(t[0]=='f' and l<11):mb+=ob(l,t) if o else vb(l,k)
print('HYB: Ora から取る',len(take),'うち FFN',[x for x in take if 'ffn' in x].__len__(),'見積もり',est.round(3),'GPU %.0fMB'%mb)
est=sum(nz(O[l,k]) if K[k][0]=='a' else nz(V[l,k]) for l in range(52) for k in range(8));mb=sum(ob(l,t) if t[0]=='a' else vb(l,k) for l in range(52) for k,t in enumerate(K) if not(t[0]=='f' and l<11));print('HYA (注意だけ Ora)',est.round(3),'GPU %.0fMB'%mb)
json.dump({"HYA":[f'blk.{l}.{t}.weight' for l in range(52) for t in K if t[0]=='a'],"HYB":take},open('hybrid.json','w'))
