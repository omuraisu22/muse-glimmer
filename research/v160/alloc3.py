# 測った効き方 (V141 と Ora) から、作り直したときのずれを見積もる
import json,sys,numpy as np
J=json.load(open('/mnt/user-data/uploads/C:--MuseWorkspace/loop/old-tools/sens-ora-s.json'));ja=np.array(J['ja']);TY=json.load(open('/home/claude/v160/types.json'))
K=('ffn_gate','ffn_up','ffn_down','attn_q','attn_k','attn_v','attn_gate','attn_output')
N=dict(ffn_gate=6656*19968,ffn_up=6656*19968,ffn_down=6656*19968,attn_q=6656*4096,attn_gate=6656*4096,attn_output=6656*4096,attn_k=6656*256,attn_v=6656*256)
BY={10:84,11:110,12:144,16:66,17:74,18:98,19:50,21:110,22:82,23:136,29:56}
c=json.load(open('/home/claude/ora/config.json'))['quantization_config']['dynamic'];import re
OB={}
for k,v in c.items():
    m=re.search(r'layers\\\.(\d+)\\\.(.*?)\$?$',k)
    if m and 'b_dtype' in v:OB[int(m[1]),{'mlp.gate_up_proj.0':'ffn_gate','mlp.gate_up_proj.1':'ffn_up','mlp.down_proj':'ffn_down','self_attn.qkv_proj.q':'attn_q','self_attn.qkv_proj.k':'attn_k','self_attn.qkv_proj.v':'attn_v','self_attn.output_gate_proj':'attn_gate','self_attn.o_proj':'attn_output'}[m[2].replace('\\','')]]=int(v['b_dtype'][4:])+(.5 if v.get('qtip_half_rate') else 0)
DO={1.5:.1467,2:.0715,2.5:.0375,3:.0185,3.5:.0098,4:.0047}          # Ora の形式の誤差 (計算で確かめた)
NEW={1.5625:.1479,2.0625:.0754,3.125:.0214,3.625:.0111,4.125:.0057}  # うちの形式 (8段/16段、重ねがけ)
JC=float(sys.argv[2]) if len(sys.argv)>2 else .6   # 日本語を手がかりに入れたときの、Ora の日本語の誤差の減り方 (仮)
V=np.array([[J['M']['V141'][f'blk.{l}.{t}.weight'] for t in K] for l in range(52)]);O=np.array([[J['M']['ORA19'][f'blk.{l}.{t}.weight'] for t in K] for l in range(52)]);S=np.array([J['M']['部品しぼり'].get(f'blk.{l}.ffn.weight',[0]*35) for l in range(52)])
tv=V.sum((0,1))  # 文章ごとの、今の V141 の合計。これでならす
def nz(x):x=x/tv;return np.array([np.median(x[ja]) if 0 else x[ja].mean(),x[~ja].mean()])
def cost(l,k,r):  # 新しい形式で r bit にしたときの (日本語, 英語)
    t=K[k];b=OB[l,t]
    if t[0]=='f' and l>=12 and TY[l][k]==16:return nz(V[l,k])*NEW[r]/.0754     # 同じ形式なので、bit の差だけ
    return nz(O[l,k])*NEW[r]/DO[b]*np.array([JC,1])
B=float(sum(N[t]*BY[TY[l][k]]/256 for l in range(52) for k,t in enumerate(K) if not(t[0]=='f' and l<11)))/1e6
def solve(B,cpu,w):
    C={};fix=np.zeros(2)
    for l in range(52):
        for k,t in enumerate(K):
            if t[0]=='f' and l<cpu:fix+=nz(V[l,k]);continue
            C[l,k]=[(r,N[t]*r/8e6,cost(l,k,r)) for r in NEW]
    lo,hi=1e-9,1
    for _ in range(60):
        m=(lo*hi)**.5;o={q:min(v,key=lambda z:z[2]@w+m*z[1]) for q,v in C.items()}
        if sum(z[1] for z in o.values())>B:lo=m
        else:hi=m
    return o,fix
if __name__=='__main__':
    print('今の GPU の重み %.0fMB'%B);w=np.array([.5,.5])
    print('Ora の配り方のまま、日本語の手がかりなし:',(sum(nz(O[l,k]) for l in range(52) for k in range(8))).round(3))
    a=sum(nz(V[l,k]) for l in range(52) for k in range(3));print('今の内訳 FFN',a.round(3),'注意',(1-a).round(3))
    print('注意だけ作り直し (今の FFN のまま): ',end='')
    for mb in (1297,1100,1500):
        C={(l,k):[(r,N[K[k]]*r/8e6,cost(l,k,r)) for r in NEW] for l in range(52) for k in range(3,8)};lo,hi=1e-9,1
        for _ in range(60):
            m=(lo*hi)**.5;o={q:min(v,key=lambda z:z[2]@w+m*z[1]) for q,v in C.items()}
            if sum(z[1] for z in o.values())>mb:lo=m
            else:hi=m
        print(f'{mb}MB →',(a+sum(z[2] for z in o.values())).round(3),end='  ')
    print()
    for cpu in (11,9,7,5,4):
        o,fix=solve(B,cpu,w);k=fix+sum(z[2] for z in o.values());r={}
        for (l,x),z in o.items():r.setdefault((0 if l<11 else 1 if l<20 else 2 if l<31 else 3 if l<42 else 4,K[x]),[]).append(z[0])
        print('CPU %d層: 日本語 %.3f 英語・コード %.3f'%(cpu,*k),'FFN の平均bit',[round(float(np.mean(sum([r.get((g,t),[]) for t in K[:3]],[]) or [0])),2) for g in range(5)],'注意',[round(float(np.mean(sum([r.get((g,t),[]) for t in K[3:]],[]))),2) for g in range(5)])
        if cpu in (7,):
            for g in range(5):print('    ',['0-10','11-19','20-30','31-41','42-51'][g],{t:round(float(np.mean(r[g,t])),2) for t in K if (g,t) in r})
