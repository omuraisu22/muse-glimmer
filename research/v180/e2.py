# 種類ごとに、よく動く部品だけ見渡せばよいか
import sys,time,numpy as np,torch
exec(open('mixexp.py').read().split("t0=time.time();G=stats")[0].replace("YV=mm(f'{l}-1.y').float()","YV=mm(f'{l}-1.y')").replace("tv,kv=V['t'].float(),V['k'].float();A_=rms(tv)*pn;den=(A_**2).sum(1)",""))
import mixest as M;from glimmer_core import Sparse,lin,F
s=Sparse('/home/claude/sp/ffn4.bin').load(l);gk=M.K2(l,'gate');nz=lambda y:y/y.norm(dim=1,keepdim=True);del s['dT'],s['u']
t0=time.time();sub=torch.randperm(n,generator=torch.Generator().manual_seed(1))[:60000].sort()[0];H=[];YY=nz(Y[sub].float())
# k-means (縮めずに、そのままの向きで)
def kmeans(X,C,it=15):
    g=torch.Generator().manual_seed(0);c=X[torch.randperm(len(X),generator=g)[:1]]
    for _ in range(C-1):d=(2-2*X@c.T).min(1)[0].clamp_min(0);c=torch.cat((c,X[torch.multinomial(d,1,generator=g)]))
    for _ in range(it):
        q=(X@c.T).argmax(1)
        for j in range(C):
            if (q==j).sum()>50:c[j]=nz(X[q==j].mean(0)[None])[0]
    return c
gt,sc=s['gt'],s['sc'];cl={C:kmeans(YY[:20000],C) for C in (4,8,16)};A={C:(YY@c.T).argmax(1) for C,c in cl.items()};print('種類分け %.0f秒'%(time.time()-t0),flush=True)
cnt={C:torch.zeros(C,19968) for C in cl};en={C:torch.zeros(C,19968) for C in cl};tot=0
half=len(sub)//2;hold=[]
for i in range(0,len(sub),2048):
    g=lin(Y[sub[i:i+2048]],gk);on=g>=gt;w=(F.silu(g)*sc)**2*on
    for C in cl:
        cnt[C].index_add_(0,A[C][i:i+2048],on.float());en[C].index_add_(0,A[C][i:i+2048],w)
    tot+=int(on.sum())
print('残す部品の割合 %.4f'%(tot/len(sub)/19968),flush=True)
for C in cl:
    for nmx,T_ in (('数',cnt[C]),('強さ',en[C])):
        cov=[];
        for j in range(C):
            v=T_[j].sort(descending=True)[0].cumsum(0);v=v/v[-1].clamp_min(1e-9);cov.append([float(torch.searchsorted(v,torch.tensor(t)))/19968 for t in (.9,.95,.98,.99)])
        m=torch.bincount(A[C],minlength=C).float();m=m/m.sum();print(f'種類{C} {nmx}で 90/95/98/99%% をおさえるのに要る部品の割合',[round(float((torch.tensor([c[k] for c in cov])*m).sum()),3) for k in range(4)],flush=True)
v=cnt[4].sum(0).sort(descending=True)[0].cumsum(0);v=v/v[-1];print('分けないとき',[round(float(torch.searchsorted(v,torch.tensor(t)))/19968,3) for t in (.9,.95,.98,.99)])
