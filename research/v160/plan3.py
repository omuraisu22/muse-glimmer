# 部品の並べかえ＋2段の bit を使うと、同じ大きさでどこまで良くなるか (計算だけ)
import json,sys,numpy as np,collections
J=json.load(open('/mnt/user-data/uploads/C:--MuseWorkspace/loop/plan-in.json'));TY=json.load(open('/home/claude/v160/types.json'));R=json.load(open('/home/claude/v160/conc.json'))
B=float(sys.argv[1]) if len(sys.argv)>1 else 5682;CPU=int(sys.argv[2]) if len(sys.argv)>2 else 11;tier=int(sys.argv[3]) if len(sys.argv)>3 else 1
K=('ffn_gate','ffn_up','ffn_down','attn_q','attn_k','attn_v','attn_gate','attn_output')
N=dict(ffn_gate=6656*19968,ffn_up=6656*19968,ffn_down=6656*19968,attn_q=6656*4096,attn_gate=6656*4096,attn_output=6656*4096,attn_k=6656*256,attn_v=6656*256)
BY={10:84,11:110,12:144,16:66,17:74,18:98,19:50,21:110,22:82,23:136,29:56};DT={16:.0754,17:.0600,22:.045,21:.018,10:.045,11:.018,18:.027,29:.118,19:.1479,23:.006}
D={1.5625:.1479,2.0625:.0754,3.125:.0219};P0=json.load(open('/home/claude/v160/v160-plan.json'))
g=lambda l:0 if l<11 else 1 if l<20 else 2 if l<31 else 3 if l<42 else 4
W=lambda l:np.array([[.01,.03,.46,1.,1.27][g(l)],[.1,.6,1.,1.28,1.39][g(l)]]);KL=np.array([.1569,.0892]);C={};now=np.zeros(2);fix=np.zeros(2)
for l in range(52):
    for k,t in enumerate(K):
        n=f'blk.{l}.{t}.weight';j=J[n];v=np.array(j['V141'][:2]);ty=TY[l][k]
        if t[0]=='f':
            s=W(l)*v*.0754/DT[ty]  # 2.06bit にしたときの、重なった中での分
            if l<CPU:fix+=W(l)*v;now+=W(l)*v;continue
            now+=W(l)*v;o=[(r,N[t]*r/8e6,s*D[r]/.0754) for r in D]
            if tier:
                p=[0,.1,.2,.32,.5,1];S=[0]+R[str(l)][t[4:]][1]+[1]
                for q in range(4,76,4):
                    a=q/78;x=np.interp(a,p,S);o.append((f'+{q}',N[t]*1.5625*(1+a)/8e6,s*((1-x)*D[1.5625]+x*D[3.125])/.0754))
        else:
            now+=W(l)*v;e=np.array(j['V160'][:2])*W(l)
            if t in('attn_k','attn_v'):o=[('q',N[t]*(4.5 if t=='attn_k' else 5.5)/8e6,e)]
            else:o=[(r,N[t]*r/8e6,e*D[r]/D[P0[n]]) for r in D]
        C[n]=o
S_=np.array([.5,.5])/now;lo,hi=1e-12,1e3
for _ in range(90):
    m=(lo*hi)**.5;o={q:min(v,key=lambda z:z[2]@S_+m*z[1]) for q,v in C.items()}
    if sum(z[1] for z in o.values())>B:lo=m
    else:hi=m
d=fix+sum(z[2] for z in o.values())
print('GPU %.0fMB CPU%d層 並べかえ%d: 今の V141 を1とした内訳 日本語 %.3f 英語・コード %.3f'%(sum(z[1] for z in o.values()),CPU,tier,*(d/now)))
if '-v' in sys.argv:
    for l in range(CPU,52):print(l,[str(o[f'blk.{l}.{t}.weight'][0]) for t in K])
    for gg in range(5):
        print(['0-10','11-19','20-30','31-41','42-51'][gg],{t:round(float(np.mean([o[f'blk.{l}.{t}.weight'][1]*8e6/N[t] for l in range(52) if g(l)==gg and f'blk.{l}.{t}.weight' in o])),2) for t in K if any(g(l)==gg and f'blk.{l}.{t}.weight' in o for l in range(52))})
