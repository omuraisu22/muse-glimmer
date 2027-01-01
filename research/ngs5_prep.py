import json,random,numpy as np,struct
U='/mnt/user-data/uploads/C:--MuseWorkspace/loop/'
D=[json.loads(x) for x in open(U+'own.jsonl',encoding='utf-8') if x.strip()]
D=[d for d in D if '\ufffd' not in d['say'] and not d['tag'].startswith('new-') and d['n']>=12]
random.Random(7).shuffle(D); print(len(D))
k=lambda d:{'ja':1,'en':0,'code':2}[d['tag'].split('-')[1]]
te,tr=D[:280],D[280:]
for nm,S in(('o',tr),('h',te)):
    np.concatenate([np.array(d['ids'],np.int32) for d in S]).tofile(nm+'.bin')
    np.array([x for d in S for x in(len(d['ids']),min(d['p'],len(d['ids'])),k(d))],np.int32).tofile(nm+'.idx')
b=np.fromfile(U+'phrases.bin',np.int32); print(len(b),b[:28])
