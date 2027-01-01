import os,sys
os.environ.update(RETUNE_ROOT='/home/claude/v160/rt',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_OUT='/home/claude/v160/rt/out',TR_EMU='/home/claude/v9/emu4.so')
os.makedirs('/home/claude/v160/rt/loop',exist_ok=True)
sys.path.insert(0,'/home/claude/muse-glimmer/src/pc')
import torch,ctypes,numpy as np,time
import glimmer_lab as gl, glimmer_make as gm
from glimmer_core import *
from glimmer_ora import hadamard
gl.HAD=hadamard(DEV)
L5=ctypes.CDLL('/home/claude/v160/emu5.so');p=lambda t:ctypes.c_void_p(t.data_ptr())
class E2(gl.Enc):
    def __init__(s):
        s.gm,s.e4=gm,gm.Encoder();s.L5=torch.tensor([-v for v in gl.S0[::-1]]+gl.S0+[-v for v in gl.S1[::-1]]+gl.S1)
    def run(s,rate,W,Fb,M,D,sc,own,Er):
        if rate==2:return s.e4.run(W,Fb,M,D,sc,own,Er)
        q=1/((W**2).mean(1)+1e-30);L5.enc5_rows(p(W),p(Fb),len(W),p(M),p(D),p(s.L5),p(sc),p(own),p(Er),p(q),2)
e=E2();C=1024;R=512;g=torch.Generator().manual_seed(0)
# 入力: 成分の大きさがばらばらで、一部の列だけ極端に大きい
A=torch.randn(C,C,generator=g);U,_=torch.linalg.qr(A);ev=torch.logspace(0,-3,C);X=(torch.randn(6000,C,generator=g)*ev.sqrt())@U.T;X[:,5]*=8;X[:,77]*=5;H=X.T@X/len(X);Y=(torch.randn(3000,C,generator=g)*ev.sqrt())@U.T;Y[:,5]*=8;Y[:,77]*=5
w=torch.randn(R,C,generator=g)*.01*torch.exp(.6*torch.randn(R,1,generator=g));w[:,100]*=6
si=(torch.randint(0,2,(C,),generator=g).float()*2-1);so=(torch.randint(0,2,(R,),generator=g).float()*2-1)
r0=(Y@w.T);err=lambda q:float((((q-w)@Y.T)**2).sum()/(r0**2).sum())
a=gl.had(gl.had(w*si,1)*1.,1)*si;print('回転の往復',float((a-w).abs().max()))
h=H.clone();h2=gl.rot_h(h,si);t=gl.had(gl.had((H*si[:,None]*si).clone(),1),0);print('H の回転',float((h2-t).abs().max()/t.abs().max()))
for rate in (2,1.5):
    for nm,ri,ro in (('なし',0,0),('入力',1,0),('両方',1,1)):
        t0=time.time();h=gm.power(H.clone(),.5).flip(0,1).contiguous()
        if ri:gl.rot_h(h,si)
        fc=gm.Fac([h]);q=w.clone()
        if ri:q=gl.had(q*si,1)
        if ro:q=gl.had(q*so[:,None],0)
        q=e.quant(rate,q,fc)
        if ro:q=gl.had(q,0)*so[:,None]
        if ri:q=gl.had(q,1)*si
        print(rate,nm,'出力の誤差 %.4f 重みの誤差 %.4f %.0f秒'%(err(q),float(((q-w)**2).sum()/(w**2).sum()),time.time()-t0),flush=True)
