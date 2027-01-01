import os,sys
os.environ.update(RETUNE_ROOT='/home/claude/v160/rt',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_OUT='/home/claude/v160/rt/out',TR_EMU='/home/claude/v9/emu4.so',TR_EMU6='/home/claude/v160/emu6.so')
sys.path.insert(0,'/home/claude/muse-glimmer/src/pc')
import torch,time
import glimmer_remake as r, glimmer_make as gm, glimmer_lab as lab
from glimmer_core import *
lab.HAD=r.hadamard(DEV);e=r.Enc();C,R=1024,512;g=torch.Generator().manual_seed(0)
A=torch.randn(C,C,generator=g);U,_=torch.linalg.qr(A);ev=torch.logspace(0,-3,C);X=(torch.randn(6000,C,generator=g)*ev.sqrt())@U.T;H=X.T@X/len(X);w=torch.randn(R,C,generator=g)*.01
for rs in ((1.5,),(2,),(1.5,1.5)):
    fc=gm.Fac([gm.power(H.clone(),.5)]);p,q=e.encode(w,fc,rs)
    u=sum(e.undo(x,r.unpack2(r.pack2(o)),s) for x,(o,s) in zip(rs,p))
    print(rs,'重みの誤差 %.4f 出力の誤差 %.4f'%(float(((q-w)**2).sum()/(w**2).sum()),float((((q-w)@X.T)**2).sum()/((w@X.T)**2).sum())),'読み戻しの違い %.1e'%float((u-q).abs().max()/q.abs().max()))
b=r.kq(w,13,H.diagonal());q=decode(b,[C,R],13);print('q5_K 誤差 %.5f'%float(((q.float()-w)**2).sum()/(w**2).sum()));b=r.kq(w,12,H.diagonal());q=decode(b,[C,R],12);print('q4_K 誤差 %.5f'%float(((q.float()-w)**2).sum()/(w**2).sum()))
