import numpy as np,json
from tokenizers import Tokenizer
tk=Tokenizer.from_file('tokenizer.json').compile()
tr=np.load('/home/claude/tr.npy').astype(np.float64)
L=open('magpie.part','rb').read().rsplit(b'\n',1)[0].decode('utf-8').split('\n')
def cnt(rows):
    c=np.zeros(202048)
    for i in range(0,len(rows),500):
        for e in tk.encode_batch([json.loads(x)['conversations'][1]['content'] for x in rows[i:i+500]],add_special_tokens=False):c+=np.bincount(np.array(e.ids),minlength=202048)
    return c
j=cnt(L[:6000]);jh=cnt(L[38000:39000])
np.save('ja.npy',j);np.save('jah.npy',jh)
he=np.load('/home/claude/he.npy').astype(np.float64)
keep=np.load('/mnt/user-data/outputs/sel/glimmer-data2.npz')['keep'];K=np.zeros(202048,bool);K[keep]=True
w=.6*(j/j.sum())+.4*(tr/tr.sum());w[~K]=0;w[[200001,200007,200008,200022,200023]]=1
o=np.argsort(-w)
for n in (8192,12288,16384,20480,24576,32768):
    m=np.zeros(202048,bool);m[o[:n]]=True;print(n,'日本語 %.2f%%'%(100*jh[m].sum()/jh.sum()),'英語など %.2f%%'%(100*he[m].sum()/he.sum()),'Q3_K %.0fMB'%(n*6656*110/256/2**20))
