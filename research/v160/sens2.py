import json,numpy as np
J=json.load(open('/mnt/user-data/uploads/C:--MuseWorkspace/loop/old-tools/sens-ora-s.json'));ja=np.array(J['ja']);K=('ffn_gate','ffn_up','ffn_down','attn_q','attn_k','attn_v','attn_gate','attn_output')
g=lambda l:0 if l<11 else 1 if l<20 else 2 if l<31 else 3 if l<42 else 4
def A(m):return np.array([[J['M'][m][f'blk.{l}.{t}.weight'] for t in K] for l in range(52)])  # 層,種類,文章
V,O=A('V141'),A('ORA19');S=np.array([J['M']['部品しぼり'].get(f'blk.{l}.ffn.weight',[0]*35) for l in range(52)])
for nm,f in (('日本語',ja),('英語・コード',~ja)):
    v,o=V[:,:,f],O[:,:,f];print(f'== {nm}  文章ごとの合計の中央: V141 {np.median(v.sum((0,1))):.3f}  Ora {np.median(o.sum((0,1))):.3f}  部品しぼり {np.median(S[:,f].sum(0)):.3f}')
    for k,t in enumerate(K):
        r=[]
        for a in range(5):
            q=[l for l in range(52) if g(l)==a];x,y=v[q,k].sum(0),o[q,k].sum(0);r.append('%.4f→%.4f(%.1f倍)'%(np.median(x),np.median(y),np.median(y/x)))
        print('  ',t.ljust(12),' | '.join(r))
    r=[]
    for a in range(5):
        q=[l for l in range(52) if g(l)==a];x,y=v[q].sum((0,1)),o[q].sum((0,1));r.append('%.4f→%.4f'%(np.median(x),np.median(y)))
    print('   全部          ',' | '.join(r))
