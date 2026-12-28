# 本物の計算とのずれが、どの単語で大きいか
import os,sys
os.environ.update(RETUNE_ROOT='/tmp/zz',RETUNE_DLL='/home/claude/lc/bt2/bin/libggml-base.so',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_Q8='/home/claude/dl/q8.gguf')
sys.path.insert(0,'/home/claude/v8')
from glimmer_core import *
torch.set_num_threads(2)
from tokenizers import Tokenizer
tk=Tokenizer.from_file('/home/claude/d2/tokenizer.json').compile()
A=Gguf(OLD);ids=np.fromfile('/tmp/ids.bin',np.int32);uni=np.unique(ids);e=table([(A,int(i)) for i in uni],uni)(ids[None]).float()
import glimmer_core as gc_
D={};b=open('/tmp/dump.bin','rb').read();p=0
while p<len(b):
    nm=b[p:p+64].split(b'\0')[0].decode();ne=np.frombuffer(b,np.int32,4,p+64);n=int(np.prod(ne))
    if nm.startswith('l_out'):D[int(nm[6:])]=torch.from_numpy(np.frombuffer(b,np.float32,n,p+80).copy()).view(-1,E)
    p+=80+4*n
x={'bf16':e.clone(),'f32':e.clone()}
L0=gc_.lin
for l in range(52):
    g=norms(A,l);n_=lambda k:f'blk.{l}.{k}.weight'
    for nm in (AT,FF):
        w={k:A.w(n_(k)) for k in nm}
        for k in x:
            gc_.lin=L0 if k=='bf16' else (lambda a,b:a.float()@b.float().T)
            x[k]=(gc_.att if nm is AT else gc_.ffn)(x[k],g,w)
        del w
    if l in (0,1,3,7,15,23,31,39,47,51):
        r=lambda a,b:float(((a-b)**2).sum(-1).div((b**2).sum(-1)).median())
        print(l,'まん中の値: 本物とのずれ bf16 %.2e f32 %.2e / bf16とf32 %.2e'%(r(x['bf16'][0],D[l]),r(x['f32'][0],D[l]),r(x['bf16'][0],x['f32'][0])),flush=True)
