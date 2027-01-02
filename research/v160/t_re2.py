import os,sys
os.environ.update(RETUNE_ROOT='/home/claude/v160/rt',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_OUT='/home/claude/v160/rt/out',TR_EMU='/home/claude/v9/emu4.so',TR_EMU6='/home/claude/v160/emu7.so')
sys.path.insert(0,'/home/claude/muse-glimmer/src/pc')
import torch,time
import glimmer_remake as r, glimmer_make as gm, glimmer_lab as lab
from glimmer_core import *
lab.HAD=r.hadamard(DEV);e=r.Enc();C,R=1024,512;g=torch.Generator().manual_seed(0)
A=torch.randn(C,C,generator=g);U,_=torch.linalg.qr(A);ev=torch.logspace(0,-3,C);X=(torch.randn(6000,C,generator=g)*ev.sqrt())@U.T;imp=torch.exp(1.2*torch.randn(C,generator=g)).sort()[0];X=X*imp;H=X.T@X/len(X);w=torch.randn(R,C,generator=g)*.01
err=lambda q,v=None:float(((((q-w)@X.T)**2).sum(1)*(1 if v is None else v)).sum()/(((w@X.T)**2).sum(1)*(1 if v is None else v)).sum())
for sw in (False,True):
    r.SWEEP=sw
    for rs,top in (((1.5,),0),((2,),0),((1.5,1.5),0),((1.5,1.5),1),((1.5,1.5),2)):
        fc=gm.Fac([gm.power(H.clone(),1.)]);p,q=e.encode(w,fc,rs,top=top);b=sum(x/2*2*.78125 if 0 else {1.5:1.5625,2:2.0625}[x]*(o.shape[0]/(C//256)) for x,(o,s) in zip(rs,p))
        u=0
        for x,(o,s) in zip(rs,p):
            v=e.undo(x,r.unpack2(r.pack2(o)),s);u=u+F.pad(v,(C-v.shape[1],0))
        print('見直し',sw,rs,'2枚目 %d組'%top,'%.2fbit'%b,'出力の誤差 %.4f'%err(q),'読み戻しの違い %.1e'%float((u-q).abs().max()/q.abs().max()))
v=torch.exp(1.5*torch.randn(R,generator=g))
for wt in (None,v):
    fc=gm.Fac([gm.power(H.clone(),1.)]);p,q=e.encode(w,fc,(1.5,),wt=wt);print('行の重さ','なし' if wt is None else 'あり','重みつきの誤差 %.4f'%err(q,v),' ふつうの誤差 %.4f'%err(q))
