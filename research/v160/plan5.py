# V161 の計画: 全部の重みを作り直す前提で、本当のずれ (重なった中での効き方) が一番小さくなる bit の配り方を決める
import json,sys,collections,argparse,numpy as np
p=argparse.ArgumentParser();p.add_argument('--gpu',type=float,default=5673);p.add_argument('--cpu',type=int,default=11);p.add_argument('--tier',type=int,default=0);p.add_argument('--tg',type=float,default=.5);p.add_argument('--ja',type=float,default=.5);p.add_argument('--out');p.add_argument('-v',action='store_true');p.add_argument('--d3',type=float,default=1.);p.add_argument('--keepatt',type=int,default=0);a=p.parse_args()
J=json.load(open('/mnt/user-data/uploads/C:--MuseWorkspace/loop/plan-in2.json'));TY=json.load(open('/home/claude/v160/types.json'));R=json.load(open('/home/claude/v160/conc.json'));P0=json.load(open('/home/claude/v160/v160-plan.json'))
K=('ffn_gate','ffn_up','ffn_down','attn_q','attn_k','attn_v','attn_gate','attn_output')
N=dict(ffn_gate=6656*19968,ffn_up=6656*19968,ffn_down=6656*19968,attn_q=6656*4096,attn_gate=6656*4096,attn_output=6656*4096,attn_k=6656*256,attn_v=6656*256)
BY={10:84,11:110,12:144,16:66,17:74,18:98,19:50,21:110,22:82,23:136,29:56};DT={16:.0754,17:.0600,22:.045,21:.018,10:.045,11:.018,18:.027,29:.118,19:.1479,23:.006}
D={1.5625:.1479,2.0625:.0754,3.0625:.0223*a.d3};D[3.125]=D[3.0625]
g=lambda l:0 if l<11 else 1 if l<20 else 2 if l<31 else 3 if l<42 else 4
nm=lambda l,t:f'blk.{l}.{t}.weight'
# 重なった中での効き方 ÷ 1枚だけの見積もり (V160 で測ったもの。種類と層のまとまりごと)。k,v は誤差が小さくて割合が決まらないので 1 前後にする
F={}
for t in K:
    for gg in range(5):
        L=[l for l in range(52) if g(l)==gg];c=np.array([J[nm(l,t)]['c_V160'] for l in L]).sum(0);e=np.array([(J[nm(l,t)]['V160'] or J[nm(l,t)]['V141'])[:2] for l in L]).sum(0);F[t,gg]=np.clip(c/e,[.005,.05],[1.5,1.8])
for gg in range(5):
    m=np.mean([F[t,gg] for t in ('attn_q','attn_gate','attn_output')],0);F['attn_k',gg]=F['attn_v',gg]=m
SM={}
for t in K:
    for m in ('V141','V160'):
        v=np.array([(J[nm(l,t)][m] or [np.nan]*4)[:2] for l in range(52)])*np.array([[.0754/DT[TY[l][K.index(t)]]] if m=='V141' else [1.] for l in range(52)])
        if m=='V160':
            for l in range(52):
                r=P0.get(nm(l,t),'keep');v[l]*=.0754/D[r] if r in D else 1.
        for l in range(52):
            L=[q for q in range(max(0,l-2),min(52,l+3)) if g(q)==g(l) and np.isfinite(v[q,0])]
            SM[m,t,l]=np.exp(.5*np.log(v[l])+.5*np.log(v[L]).mean(0)) if np.isfinite(v[l,0]) and L else None
BT=(1.5625,2.0625,3.0625);C={};fix=np.zeros(2);ref=np.zeros(2)
for l in range(52):
    for k,t in enumerate(K):
        j=J[nm(l,t)];f=F[t,g(l)];v=np.array(j['V141'][:2]);ty=TY[l][k];ref+=f*v
        if t[0]=='f':
            if l<a.cpu:fix+=f*v;continue
            s=f*SM['V141',t,l];o=[(r,N[t]*r/8e6,s*D[r]/.0754) for r in BT]
            if a.tier:
                q=[0,.1,.2,.32,.5,1];S=[0]+R[str(l)][t[4:]][1]+[1]
                for n in (26,39,52):
                    x=np.interp(n/78,q,S);e=((1-x)*D[1.5625]+x*D[3.0625])/.0754;u=((1-n/78)*D[1.5625]+n/78*D[3.0625])/.0754  # u: 大事さが全部同じだったとき
                    o.append((f't{n}',N[t]*(50+48*n/78)/256/1e6,s*(u+(e-u)*(a.tg if t!='ffn_down' else 1))))
        else:
            e=f*np.array((j['V160'] or j['V141'])[:2]);es=f*SM['V160',t,l] if t not in('attn_k','attn_v') else None
            if t in('attn_k','attn_v'):o=[({'attn_k':'q4_K','attn_v':'q5_K'}[t],N[t]*(4.5 if t=='attn_k' else 5.5)/8e6,e)]
            else:o=[(r,N[t]*r/8e6,es*D[r]/.0754) for r in BT]
            if a.keepatt and l<12:o.append(('keep',N[t]*BY[ty]/256/1e6,f*v))
        C[l,k]=o
for l in range(a.cpu,52):
    A,Bq=C.pop((l,0)),C.pop((l,1));C[l,0]=[(x[0],x[1]+y[1],x[2]+y[2]) for x,y in zip(A,Bq)]
w=np.array([a.ja,1-a.ja])/ref;lo,hi=1e-12,1e3
for _ in range(90):
    m=(lo*hi)**.5;o={q:min(v,key=lambda z:z[2]@w+m*z[1]) for q,v in C.items()}
    if sum(z[1] for z in o.values())>a.gpu:lo=m
    else:hi=m
for l in range(a.cpu,52):
    z=o[l,0];o[l,0]=(z[0],z[1]/2,z[2]/2);o[l,1]=o[l,0]
# 部品の並べかえは、その層の gate・up・down がそろって作り直されるので、そのままでよい
d=fix+sum(z[2] for z in o.values());print('GPU %.0fMB CPU%d層 2段%d: 内訳の合計 (V141 の重みを、学習なしで置いたとき=1) 日本語 %.3f 英語・コード %.3f  うちCPU側 %.3f %.3f'%(sum(z[1] for z in o.values()),a.cpu,a.tier,*(d/ref),*(fix/ref)))
if a.v:
    for l in range(52):print(l,[str(o[l,k][0]) if (l,k) in o else '-' for k in range(8)])
    for gg in range(5):print(['0-10','11-19','20-30','31-41','42-51'][gg],{t:round(float(np.mean([o[l,k][1]*8e6/N[t] for l in range(52) if g(l)==gg and (l,k) in o])),2) for k,t in enumerate(K) if any(g(l)==gg and (l,k) in o for l in range(52))},'残り',(sum(o[l,k][2] for l in range(52) for k in range(8) if g(l)==gg and (l,k) in o)/ref).round(3))
if a.out:json.dump({nm(l,K[k]):z[0] for (l,k),z in o.items()},open(a.out,'w'),indent=0)
