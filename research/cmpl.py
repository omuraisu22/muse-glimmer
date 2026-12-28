import os,sys,time
os.environ.update(RETUNE_ROOT='/tmp/zz',RETUNE_DLL='/home/claude/lc/bt2/bin/libggml-base.so',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_Q8='/home/claude/dl/q8.gguf')
sys.path.insert(0,'/home/claude/v8')
from glimmer_core import *
import glimmer_core as gc_
torch.set_num_threads(2)
A=Gguf(OLD);ids=np.fromfile('/tmp/ids.bin',np.int32)
e=table([(A,int(i)) for i in np.unique(ids)],np.unique(ids))
x=e(ids[None]).float();y=x.clone();t0=time.time()
for l in range(52):
    g=norms(A,l);n_=lambda k:f'blk.{l}.{k}.weight'
    w={k:A.w(n_(k)).to(BF) for k in AT};x=att(x,g,w)
    g2={**g,'rope':True};y=att(y,g2,w);del w
    w={k:A.w(n_(k)).to(BF) for k in FF};x=ffn(x,g,w);y=ffn(y,g,w);del w
    if l%13==12:print(l,round(time.time()-t0),flush=True)
on=A.w('output_norm.weight');R=torch.from_numpy(np.fromfile('/tmp/ref.bin',np.float32).reshape(len(ids),-1))
d,t,_=A.t['output.weight'];rb=d[0]//TYPES[t][1]*TYPES[t][2]
zx,zy=[],[]
for i in range(0,d[1],16384):
    n=min(16384,d[1]-i);w=decode(A.raw('output.weight',i*rb,n*rb),[d[0],n],t).float()
    zx.append((rms(x[0])*on)@w.T);zy.append((rms(y[0])*on)@w.T)
b=F.log_softmax(R,-1)
for nm,q in(('直した計算',zx),('前の計算 (全部の層で回転)',zy)):
    q=logp(torch.cat(q,1));kl=(b.exp()*(b-q)).sum(-1)
    print(nm,'llama.cpp とのずれ 平均 %.5f 最大 %.5f  一番の単語が同じ %.1f%%'%(kl.mean(),kl.max(),100*(b.argmax(-1)==q.argmax(-1)).float().mean()))
