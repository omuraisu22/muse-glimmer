# 「分け合い」の計画: V170 のずれの内訳 (attr-V170.json) と、部品ごとの誤差 (parts-V170.npz) から、層ごとに CPU に回す部品と、GPU の重みの bit を決める
import json,argparse,numpy as np
p=argparse.ArgumentParser();U='/mnt/user-data/uploads/C:--MuseWorkspace/loop/'
p.add_argument('--attr',default=U+'attr-V170.json');p.add_argument('--seed',default=U+'v170-plan.json');p.add_argument('--parts',default=U+'parts-V170.npz');p.add_argument('--gpu',type=float,default=5671);p.add_argument('--ja',type=float,default=.5);p.add_argument('--stick',type=float,default=.02)
p.add_argument('--t0',type=float,default=40,help='CPU の、部品の数によらない時間 (us)');p.add_argument('--tp',type=float,default=.25,help='CPU の、部品1個の時間 (us)');p.add_argument('--gbs',type=float,default=183);p.add_argument('--slack',type=float,default=0,help='GPU が CPU を待ってよい時間 (us)');p.add_argument('--dc',type=float,default=.0123);p.add_argument('--max',type=int,default=3072);p.add_argument('--fix',type=int,default=-1);p.add_argument('--near',default='/home/claude/v190/v190-plan.json',help='注意の重みは、できればこの計画と同じ bit にする (作り直さずに使える)');p.add_argument('--out',default='');p.add_argument('--split',default='');p.add_argument('-v',action='store_true');a=p.parse_args()
J=json.load(open(a.attr));S=json.load(open(a.seed));NR=json.load(open(a.near));ja=np.array(J['日本語か']);W=J['重み'];kl=np.array(J['ずれ']);kl=kl if kl.ndim==1 else kl[:,0];ref=np.array([kl[ja].mean(),kl[~ja].mean()])
K=('ffn_gate','ffn_up','ffn_down','attn_q','attn_k','attn_v','attn_gate','attn_output');N=dict(ffn_gate=6656*19968,ffn_up=6656*19968,ffn_down=6656*19968,attn_q=6656*4096,attn_gate=6656*4096,attn_output=6656*4096,attn_k=6656*256,attn_v=6656*256)
D={1.5625:.1479,2.0625:.0754,3.0625:.0205};BT=(1.5625,2.0625,3.0625);nm=lambda l,t:f'blk.{l}.{t}.weight';g=lambda l:0 if l<11 else 1 if l<20 else 2 if l<31 else 3 if l<42 else 4;L0=11
c={(l,t):np.array([np.array(W[nm(l,t)]['c'])[:,0][ja].mean(),np.array(W[nm(l,t)]['c'])[:,0][~ja].mean()]) for l in range(52) for t in K}
u={}
for t in K:
    if t in('attn_k','attn_v'):continue
    q=np.array([c[l,t]/D[S[nm(l,t)]] if S.get(nm(l,t)) in D else [np.nan]*2 for l in range(52)])
    for l in range(52):
        L=[i for i in range(max(0,l-2),min(52,l+3)) if np.isfinite(q[i,0]) and (t[0]=='f' or g(i)==g(l))]
        if L:m=np.clip(q[L],1e-6,None);o=np.clip(q[l],1e-6,None) if np.isfinite(q[l,0]) else m.mean(0);u[l,t]=np.exp(.5*np.log(o)+.5*np.log(m).mean(0))
S3=lambda f:sum(v for (l,t),v in c.items() if f(l,t));fix=S3(lambda l,t:l<L0 and t[0]=='f')+S3(lambda l,t:t in('attn_k','attn_v'));gb=sum(N['attn_k']*4.5+N['attn_v']*5.5 for l in range(52))/8e6;w=np.array([a.ja,1-a.ja])/ref
Z=np.load(a.parts) if a.parts!='none' else None;NS=[n for n in range(0,a.max+1,256)] if a.fix<0 else [a.fix];O={};SH={}
for l in range(L0,52):
    if Z is None:eh=ed=np.ones(19968)/19968
    else:z=Z[str(l)];eh,ed=z[1]/z[1].sum(),z[2]/z[2].sum()
    Cg=(u[l,'ffn_gate']*D[S[nm(l,'ffn_gate')]]+u[l,'ffn_up']*D[S[nm(l,'ffn_up')]])@w;Cd=(u[l,'ffn_down']*D[S[nm(l,'ffn_down')]])@w;od=np.argsort(-(eh*Cg+ed*Cd));SH[l]=od,np.r_[0,eh[od].cumsum()],np.r_[0,ed[od].cumsum()];o=[]
    for rg in BT:
        for rd in BT:
            for n in NS:
                mb=(19968-n)*6656*(2*rg+rd)/8e6;tg=mb/a.gbs*1e3+15
                if n and a.t0+a.tp*n>tg+a.slack:continue
                sg,sd=SH[l][1][n],SH[l][2][n];e=(u[l,'ffn_gate']+u[l,'ffn_up'])*((1-sg)*D[rg]+sg*a.dc)+u[l,'ffn_down']*((1-sd)*D[rd]+sd*a.dc);o.append(((rg,rd,n),mb,e))
    O[l,'ffn']=o
for l in range(52):
    for t in('attn_q','attn_gate','attn_output'):O[l,t]=[((r,),N[t]*r/8e6,u[l,t]*D[r]*(1-a.stick*(r==NR[nm(l,t)]))) for r in BT]
def solve(gpu):
    lo,hi=1e-12,1e3
    for _ in range(90):
        m=(lo*hi)**.5;o={q:min(v,key=lambda z:z[2]@w+m*z[1]) for q,v in O.items()}
        if sum(z[1] for z in o.values())+gb>gpu:lo=m
        else:hi=m
    o={q:min(v,key=lambda z:z[2]@w+hi*z[1]) for q,v in O.items()};tot=sum(z[1] for z in o.values())+gb
    while True:  # 残りの容量に入る中で、いちばん得な取りかえをくり返す
        b=None
        for q,v in O.items():
            for z in v:
                d=z[1]-o[q][1];e=(o[q][2]-z[2])@w
                if e>1e-9 and tot+d<=gpu and (b is None or e/max(d,.5)>b[0]):b=(e/max(d,.5),q,z)
        if b is None:break
        tot+=b[2][1]-o[b[1]][1];o[b[1]]=b[2]
    return o,tot
now=fix+sum(u[l,t]*D[S[nm(l,t)]] for l in range(52) for t in K if S.get(nm(l,t)) in D)
for gpu in sorted({a.gpu-200,a.gpu-100,a.gpu,a.gpu+100}):
    o,z=solve(gpu);e=(fix+sum(v[2] for v in o.values()))/now;F=[o[l,'ffn'] for l in range(L0,52)];cnt={}
    for v in F:cnt[v[0][:2]]=cnt.get(v[0][:2],0)+1
    print('GPU %.0fMB: 日本語 %.3f 英語・コード %.3f  FFN %s  CPU の部品 平均 %.0f  (注意 %s)'%(z,*e,{f'{k[0]:.2f}/{k[1]:.2f}':n for k,n in sorted(cnt.items())},np.mean([v[0][2] for v in F]),{t[5:]:[sum(o[l,t][0][0]==r for l in range(52)) for r in BT] for t in('attn_q','attn_gate','attn_output')}))
o,z=solve(a.gpu)
if a.v:
    for l in range(L0,52):r=o[l,'ffn'];print(l,r[0],'%.0fMB'%r[1],'上位の部品が占める誤差 gate・up %.2f down %.2f'%(SH[l][1][r[0][2]],SH[l][2][r[0][2]]),'CPU %.0fus GPU %.0fus'%(a.t0+a.tp*r[0][2],r[1]/a.gbs*1e3+15))
if a.out:
    P={}
    for l in range(52):
        for t in('attn_q','attn_gate','attn_output'):P[nm(l,t)]=o[l,t][0][0]
        P[nm(l,'attn_k')],P[nm(l,'attn_v')]='q4_K','q5_K'
        if l<L0:P.update({nm(l,'ffn_gate'):'q2_K',nm(l,'ffn_up'):'q2_K',nm(l,'ffn_down'):'q3_K'})
        else:r=o[l,'ffn'][0];P.update({nm(l,'ffn_gate'):r[0],nm(l,'ffn_up'):r[0],nm(l,'ffn_down'):r[1]})
    json.dump(P,open(a.out,'w'),indent=0);np.savez(a.split,**{str(l):np.sort(SH[l][0][:o[l,'ffn'][0][2]]).astype(np.int32) for l in range(L0,52) if o[l,'ffn'][0][2]})
