# V180 の計画: V170 のずれの内訳 (attr-V170.json、重なった中での本当の効き方) を使って、bit の配り方を決め直す
import json,sys,argparse,numpy as np
p=argparse.ArgumentParser();p.add_argument('--attr',default='/mnt/user-data/uploads/C:--MuseWorkspace/loop/attr-V170.json');p.add_argument('--seed',default='/home/claude/v160/v170-plan.json');p.add_argument('--cpu',type=int,default=13);p.add_argument('--gpu',type=float,default=5666);p.add_argument('--ja',type=float,default=.5);p.add_argument('--stick',type=float,default=.03);p.add_argument('--out');p.add_argument('-v',action='store_true');a=p.parse_args()
J=json.load(open(a.attr));S=json.load(open(a.seed));ja=np.array(J['日本語か']);W=J['重み'];kl=np.array(J['ずれ']);ref=np.array([kl[ja].mean(),kl[~ja].mean()])
K=('ffn_gate','ffn_up','ffn_down','attn_q','attn_k','attn_v','attn_gate','attn_output');N=dict(ffn_gate=6656*19968,ffn_up=6656*19968,ffn_down=6656*19968,attn_q=6656*4096,attn_gate=6656*4096,attn_output=6656*4096,attn_k=6656*256,attn_v=6656*256)
D={1.5625:.1479,2.0625:.0754,3.0625:.0205};BT=(1.5625,2.0625,3.0625);nm=lambda l,t:f'blk.{l}.{t}.weight';g=lambda l:0 if l<11 else 1 if l<20 else 2 if l<31 else 3 if l<42 else 4
c={}
for l in range(52):
    for t in K:
        x=np.array(W[nm(l,t)]['c'])[:,0];c[l,t]=np.array([x[ja].mean(),x[~ja].mean()])
print('ずれ',ref.round(4),'内訳の合計',(sum(c.values())).round(4),'CPU の11層の FFN',sum(c[l,t] for l in range(11) for t in K[:3]).round(4),'k・v',sum(c[l,t] for l in range(52) for t in('attn_k','attn_v')).round(4))
u={}  # 1bit あたりの効き方にそろえて、となりの層とならす
for t in K:
    if t in('attn_k','attn_v'):continue
    q=np.array([c[l,t]/D[S[nm(l,t)]] if S[nm(l,t)] in D else [np.nan]*2 for l in range(52)])
    for l in range(52):
        L=[i for i in range(max(0,l-2),min(52,l+3)) if np.isfinite(q[i,0]) and (t[0]=='f' or g(i)==g(l))]
        if L:m=np.clip(q[L],1e-6,None);o=np.clip(q[l],1e-6,None) if np.isfinite(q[l,0]) else m.mean(0);u[l,t]=np.exp(.5*np.log(o)+.5*np.log(m).mean(0))
C={};fix=sum(c[l,t] for l in range(a.cpu) for t in K[:3])+sum(c[l,t] for l in range(52) for t in('attn_k','attn_v'));gb=sum(N['attn_k']*4.5+N['attn_v']*5.5 for l in range(52))/8e6
for l in range(52):
    for t in K:
        if t in('attn_k','attn_v') or t[0]=='f' and l<a.cpu:continue
        C[l,t]=[(r,N[t]*r/8e6,u[l,t]*D[r]*(1-a.stick*(r==S[nm(l,t)]))) for r in BT]
for l in range(a.cpu,52):  # gate と up は同じ bit
    A,B=C.pop((l,'ffn_gate')),C.pop((l,'ffn_up'));C[l,'ffn_gate']=[(x[0],x[1]+y[1],x[2]+y[2]) for x,y in zip(A,B)]
w=np.array([a.ja,1-a.ja])/ref;lo,hi=1e-12,1e3
for _ in range(90):
    m=(lo*hi)**.5;o={q:min(v,key=lambda z:z[2]@w+m*z[1]) for q,v in C.items()}
    if sum(z[1] for z in o.values())+gb>a.gpu:lo=m
    else:hi=m
P={}
for (l,t),z in o.items():
    P[nm(l,t)]=z[0]
    if t=='ffn_gate':P[nm(l,'ffn_up')]=z[0]
for l in range(52):P[nm(l,'attn_k')],P[nm(l,'attn_v')]='q4_K','q5_K'
for l in range(11,a.cpu):P.update({nm(l,'ffn_gate'):'q2_K',nm(l,'ffn_up'):'q2_K',nm(l,'ffn_down'):'q3_K'})
est=fix+sum(u[l,t]*D[P[nm(l,t)]] for l in range(52) for t in K if nm(l,t) in P and P[nm(l,t)] in D);now=sum(c[l,t] for l in range(11) for t in K[:3])+sum(c[l,t] for l in range(52) for t in('attn_k','attn_v'))+sum(u[l,t]*D[S[nm(l,t)]] for l in range(52) for t in K if S.get(nm(l,t)) in D)
ch={k:(S.get(k),v) for k,v in P.items() if S.get(k)!=v};print('CPU%d層 GPU %.0fMB: 見込み (V170=1) 日本語 %.3f 英語・コード %.3f、変わる重み %d枚'%(a.cpu,sum(z[1] for z in o.values())+gb,*(est/now),len(ch)))
if a.v:
    for k,v in ch.items():print(k,v)
if a.out:json.dump(P,open(a.out,'w'),indent=0)
