# V190 の計画: V170 のずれの内訳 (attr-V170.json) と、「清書」で gate・up のずれが減る割合から、bit の配り方を決め直す
import json,argparse,numpy as np
p=argparse.ArgumentParser();U='/mnt/user-data/uploads/C:--MuseWorkspace/loop/';p.add_argument('--attr',default=U+'attr-V170.json');p.add_argument('--seed',default=U+'v170-plan.json');p.add_argument('--tau',type=float,default=.61);p.add_argument('--tau15',type=float);p.add_argument('--taud',type=float,default=1.);p.add_argument('--ek',type=float,default=.48,help='選んだ部品の down の誤差のうち、直せる割合');p.add_argument('--f0',type=int,default=20,help='清書をつける、はじめの層');p.add_argument('--local',help='fine-result.json と名前 (F171)。層ごとの誤差の減り方を使う');p.add_argument('--gpu',type=float,default=5660);p.add_argument('--ja',type=float,default=.5);p.add_argument('--stick',type=float,default=.03);p.add_argument('--l0',type=int,default=11);p.add_argument('--out');p.add_argument('-v',action='store_true');a=p.parse_args();a.tau15=a.tau15 or a.tau
J=json.load(open(a.attr));S=json.load(open(a.seed));ja=np.array(J['日本語か']);W=J['重み'];kl=np.array(J['ずれ']);kl=kl if kl.ndim==1 else kl[:,0];ref=np.array([kl[ja].mean(),kl[~ja].mean()])
K=('ffn_gate','ffn_up','ffn_down','attn_q','attn_k','attn_v','attn_gate','attn_output');N=dict(ffn_gate=6656*19968,ffn_up=6656*19968,ffn_down=6656*19968,attn_q=6656*4096,attn_gate=6656*4096,attn_output=6656*4096,attn_k=6656*256,attn_v=6656*256)
D={1.5625:.1479,2.0625:.0754,3.0625:.0205};BT=(1.5625,2.0625,3.0625);nm=lambda l,t:f'blk.{l}.{t}.weight';g=lambda l:0 if l<11 else 1 if l<20 else 2 if l<31 else 3 if l<42 else 4
c={(l,t):np.array([np.array(W[nm(l,t)]['c'])[:,0][ja].mean(),np.array(W[nm(l,t)]['c'])[:,0][~ja].mean()]) for l in range(52) for t in K}
S3=lambda f:sum(v for (l,t),v in c.items() if f(l,t))
print('ずれ',ref.round(4),'内訳の合計',S3(lambda l,t:1).round(4),'\n CPU の FFN',S3(lambda l,t:l<a.l0 and t[0]=='f').round(4),' gate・up',S3(lambda l,t:l>=a.l0 and t in K[:2]).round(4),' down',S3(lambda l,t:l>=a.l0 and t==K[2]).round(4),' 注意 q・gate',S3(lambda l,t:t in('attn_q','attn_gate')).round(4),' o',S3(lambda l,t:t=='attn_output').round(4),' k・v',S3(lambda l,t:t in('attn_k','attn_v')).round(4))
u={}
for t in K:
    if t in('attn_k','attn_v'):continue
    q=np.array([c[l,t]/D[S[nm(l,t)]] if S.get(nm(l,t)) in D else [np.nan]*2 for l in range(52)])
    for l in range(52):
        L=[i for i in range(max(0,l-2),min(52,l+3)) if np.isfinite(q[i,0]) and (t[0]=='f' or g(i)==g(l))]
        if L:m=np.clip(q[L],1e-6,None);o=np.clip(q[l],1e-6,None) if np.isfinite(q[l,0]) else m.mean(0);u[l,t]=np.exp(.5*np.log(o)+.5*np.log(m).mean(0))
C={};fix=S3(lambda l,t:l<a.l0 and t[0]=='f')+S3(lambda l,t:t in('attn_k','attn_v'));gb=sum(N['attn_k']*4.5+N['attn_v']*5.5 for l in range(52))/8e6;TL={}
if a.local:
    f_,n_=a.local.rsplit(':',1)
    for x in json.load(open(f_))[n_+'|層']:
        q=x['誤差の内訳'];Ed,Eg,s_,al=q['gate・up を全部直す'],q['down を全部直す'],q['選んだ部品の gate・up を直す'],q['選んだ部品を全部直す'];td=1-a.ek*(s_-al)/Ed;tg=min(1,max(.2,(q['清書']-td*Ed)/Eg));TL[x['層']]=(tg,td,0,q) if x['層']>=a.f0 else (1,1,0,q)
    print('層ごとの残り (gate・up、down、そのほか):',{l:tuple(round(z,2) for z in v[:3]) for l,v in TL.items()})
def T(t,r,l=None):
    if t[0]!='f':return 1.
    if l in TL:return min(1.,TL[l][0]+TL[l][2]) if t in K[:2] else min(1.,TL[l][1]+TL[l][2])
    return a.taud if t==K[2] else a.tau15 if r<2 else a.tau
for l in range(52):
    for t in K:
        if t in('attn_k','attn_v') or t[0]=='f' and l<a.l0:continue
        C[l,t]=[(r,N[t]*r/8e6,u[l,t]*D[r]*T(t,r,l)*(1-a.stick*(r==S[nm(l,t)]))) for r in BT]
for l in range(a.l0,52):
    A,B=C.pop((l,'ffn_gate')),C.pop((l,'ffn_up'));C[l,'ffn_gate']=[(x[0],x[1]+y[1],x[2]+y[2]) for x,y in zip(A,B)]
w=np.array([a.ja,1-a.ja])/ref
def solve(gpu):
    lo,hi=1e-12,1e3
    for _ in range(90):
        m=(lo*hi)**.5;o={q:min(v,key=lambda z:z[2]@w+m*z[1]) for q,v in C.items()}
        if sum(z[1] for z in o.values())+gb>gpu:lo=m
        else:hi=m
    P={}
    for (l,t),z in o.items():
        P[nm(l,t)]=z[0]
        if t=='ffn_gate':P[nm(l,'ffn_up')]=z[0]
    for l in range(52):P[nm(l,'attn_k')],P[nm(l,'attn_v')]='q4_K','q5_K'
    for l in range(11,a.l0):P.update({nm(l,'ffn_gate'):'q2_K',nm(l,'ffn_up'):'q2_K',nm(l,'ffn_down'):'q3_K'})
    return P,sum(z[1] for z in o.values())+gb
est=lambda P,t_=True:fix+sum(u[l,t]*D[P[nm(l,t)]]*(T(t,P[nm(l,t)],l) if t_ else 1) for l in range(52) for t in K if nm(l,t) in P and P[nm(l,t)] in D)
now=est(S,False);print('見込み (V170=1): V170＋清書 日本語 %.3f 英語・コード %.3f'%tuple(est(S)/now))
for gpu in sorted({a.gpu,a.gpu-110,a.gpu-220,a.gpu+109}):
    P,z=solve(gpu);ch={k:(S.get(k),v) for k,v in P.items() if S.get(k)!=v};cnt={t:{r:sum(P.get(nm(l,t))==r for l in range(52)) for r in BT} for t in('ffn_gate','ffn_down','attn_q','attn_gate','attn_output')}
    print('GPU %.0fMB: 日本語 %.3f 英語・コード %.3f、変わる重み %d枚'%(z,*(est(P)/now),len(ch)),cnt)
P,z=solve(a.gpu)
if a.v:
    for l in range(52):print(l,[P.get(nm(l,t)) for t in('ffn_gate','ffn_down','attn_q','attn_gate','attn_output')])
if a.out:json.dump(P,open(a.out,'w'),indent=0)
