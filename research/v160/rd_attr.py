import json,collections,sys,os
import numpy as np
L='loop/'
b=json.load(open(L+'sens-ora.json',encoding='utf-8'));n_=json.load(open(L+'sens-v160.json',encoding='utf-8'))
S={k:{x:np.array(v) for x,v in b['重み'][k].items()} for k in ('V141','ORA19')};S['V160']={**S['V141'],**{x:np.array(v) for x,v in n_['重み']['V160'].items()}}
GL=((0,10),(11,19),(20,30),(31,41),(42,51));TY=('attn_q','attn_k','attn_v','attn_gate','attn_output','ffn_gate','ffn_up','ffn_down')
for m in sys.argv[1:]:
    p=L+'attr-%s.json'%m
    if not os.path.exists(p):print(m,'まだ');continue
    a=json.load(open(p,encoding='utf-8'));ja=np.array(a['日本語か']);kl=np.array(a['ずれ']);C={x:np.array(v['c']) for x,v in a['重み'].items()}
    T=sum(C.values());print('=====',m,'ずれ 日 %.4f 英 %.4f  内訳の合計 日 %.4f 英 %.4f  かたより 日 %.4f 英 %.4f  縮み 日 %.4f 英 %.4f'%(kl[ja].mean(),kl[~ja].mean(),T[ja,0].mean(),T[~ja,0].mean(),T[ja,1].mean(),T[~ja,1].mean(),T[ja,2].mean(),T[~ja,2].mean()))
    print('%-12s'%'英語・コード',*['%-32s'%('%d-%d'%g) for g in GL])
    for lang,mk in (('日',ja),('英',~ja)):
        print(lang,'  各欄: 内訳(かたより,縮み) 1枚だけの見積もり → 比')
        tot=np.zeros((5,4))
        for t in TY:
            r=[]
            for i,g in enumerate(GL):
                X=['blk.%d.%s.weight'%(l,t) for l in range(g[0],g[1]+1)];c=sum(C[x] for x in X if x in C)
                if np.ndim(c)==0:r.append('-'.ljust(32));continue
                s=sum(S[m][x] for x in X if x in S[m]);s=np.median(s[mk])/np.median(s[mk])*s[mk].mean();c=c[mk].mean(0);tot[i]+=[*c,s];r.append(('%.4f(%.4f,%.4f) %.4f→%.2f'%(*c,s,c[0]/s)).ljust(32))
            print('%-12s'%t,*r)
        print('%-12s'%'合計',*[('%.4f(%.4f,%.4f) %.4f→%.2f'%(*q,q[0]/q[3])).ljust(32) for q in tot])
    e=collections.defaultdict(list)
    for x,v in a['重み'].items():e[x.split('.')[2]].append((v['かたより'],v['誤差'],v['縮み']))
    print('誤差のうち かたよりの割合 / 誤差 / 縮み（平均）',{t:tuple(np.round(np.mean(e[t],0),3)) for t in TY})
