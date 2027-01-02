# 本当のずれの内訳 (attr) をもとに、V141 のどの重みを、何 bit で作り直すかを決める
import json,sys,collections,numpy as np
J=json.load(open('/mnt/user-data/uploads/C:--MuseWorkspace/loop/plan-in.json'));TY=json.load(open('/home/claude/v160/types.json'))
B=float(sys.argv[1]) if len(sys.argv)>1 else 5682;out=sys.argv[2] if len(sys.argv)>2 else None;CPU=int(sys.argv[3]) if len(sys.argv)>3 else 11
K=('ffn_gate','ffn_up','ffn_down','attn_q','attn_k','attn_v','attn_gate','attn_output')
N=dict(ffn_gate=6656*19968,ffn_up=6656*19968,ffn_down=6656*19968,attn_q=6656*4096,attn_gate=6656*4096,attn_output=6656*4096,attn_k=6656*256,attn_v=6656*256)
BY={10:84,11:110,12:144,16:66,17:74,18:98,19:50,21:110,22:82,23:136,29:56}
D={1.5625:.1479,2.0625:.0754,3.125:.0219};P0=json.load(open('/home/claude/v160/v160-plan.json'))
g=lambda l:0 if l<11 else 1 if l<20 else 2 if l<31 else 3 if l<42 else 4
WJ,WE=[.01,.03,.46,1.,1.27],[.1,.6,1.,1.28,1.39]
W=lambda l:np.array([WJ[g(l)],WE[g(l)]])
KL=np.array([.1569,.0892])
C={}
for l in range(52):
    for k,t in enumerate(K):
        if t[0]=='f' and l<CPU:continue
        n=f'blk.{l}.{t}.weight';j=J[n];c=np.array(j['c']);v=np.array(j['V141'][:2]);w=W(l);own=np.minimum(w*v,4*np.abs(v)) ;o=[]
        o.append(('keep',N[t]*BY[TY[l][k]]/256/1e6,np.zeros(2)))
        base=lambda r:-2*c+own+w*r   # r: 作り直したあとの、1枚だけの見積もり
        if t in('attn_k','attn_v') and j['V160']:o.append(({'attn_k':'q4_K','attn_v':'q5_K'}[t],N[t]*(4.5 if t=='attn_k' else 5.5)/8e6,base(np.array(j['V160'][:2]))))
        elif t[0]=='a':
            p=P0[n];e=np.array(j['V160'][:2])
            for r in D:o.append((r,N[t]*r/8e6,base(e*D[r]/D[p])))
        else:
            p=P0[n]
            for r in D:
                if p!='keep':e=np.array(j['V160'][:2])*D[r]/D[p]
                else:e=v*D[r]/.0754*(1.2 if r<2 else 1.1)
                if r==2.0625 and p=='keep':continue
                o.append((r,N[t]*r/8e6,base(e)))
        C[n]=o
S=np.array([.5,.5])/KL
lo,hi=1e-12,1
for _ in range(70):
    m=(lo*hi)**.5;o={q:min(v,key=lambda z:z[2]@S+m*z[1]) for q,v in C.items()}
    if sum(z[1] for z in o.values())>B:lo=m
    else:hi=m
d=sum(z[2] for z in o.values());print('GPU %.0fMB  ずれの見込み 日本語 %.4f (%.2f倍)  英語・コード %.4f (%.2f倍)  取りかえる %d枚'%(sum(z[1] for z in o.values()),KL[0]+d[0],1+d[0]/KL[0],KL[1]+d[1],1+d[1]/KL[1],sum(z[0]!='keep' for z in o.values())))
if '-q' not in sys.argv:
    for gg in range(5):
        r=collections.defaultdict(collections.Counter)
        for n,z in o.items():
            l,t=int(n.split('.')[1]),n.split('.')[2]
            if g(l)==gg:r[t][str(z[0])]+=1
        print(['0-10','11-19','20-30','31-41','42-51'][gg],{t:dict(r[t]) for t in K if t in r})
if out and out!='-':json.dump({n:z[0] for n,z in o.items()},open(out,'w'),indent=0)
