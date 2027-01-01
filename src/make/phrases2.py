# 今の表に、V141 自身の文章 (全部) の並びを足す。件2以上、割合0.4以上。own で外れるとわかった並びは消す
import json,collections,numpy as np
U='/mnt/user-data/uploads/C:--MuseWorkspace/loop/'
D=[json.loads(x) for x in open(U+'own.jsonl',encoding='utf-8') if x.strip()]
D=[d for d in D if '\ufffd' not in d['say'] and not d['tag'].startswith('new-') and d['n']>=12]
b=np.fromfile(U+'phrases.bin',np.int32).reshape(-1,7)
P={tuple(r[:4].tolist()):(int(r[5]),int(r[6])) for r in b}; print(len(P))
K=collections.defaultdict(collections.Counter)
for d in D:
    t=d['ids']
    for i in range(max(d['p'],4),len(t)):
        for n in (2,3,4): K[tuple(t[i-n:i])+(-1,)*(4-n)][t[i]]+=1
add=cut=0
for k,c in K.items():
    s=sum(c.values())
    if s<2: continue
    t,m=c.most_common(1)[0]
    if (m-.5)/s>=.4: P[k]=(t,1000); add+=1
    elif s>=4 and P.pop(k,None): cut+=1
a=np.array([[*k,1,*v] for k,v in P.items()],np.int32); a.tofile('/mnt/user-data/outputs/phrases2.bin')
print('足した・直した',add,'消した',cut,'全部',len(a),a.nbytes, '最大の番号',a[:,:4].max(),a[:,5].max())
