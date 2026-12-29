import sys;sys.path.insert(0,'/home/claude/v8')
import ctypes,torch,numpy as np,time
from glimmer_core import Gguf,Q8,BF
from glimmer_make import power,ridge,Fac
import glimmer_make as gm
gm.SWEEPS=0;torch.set_num_threads(2);torch.set_grad_enabled(False)
E4=ctypes.CDLL('./emu4.so');P=lambda t:ctypes.c_void_p(t.data_ptr());LEV=torch.from_numpy(np.load('/home/claude/tcq2/L16.npy')).float().contiguous()
T=Gguf(Q8)
def encode(w,fc,wt):
    R,C=w.shape;Er=torch.empty(R,C)
    for b in range(C//256):
        a=b*256;M1,Mb,Db=fc.col(a);F=(Er[:,:a]@M1).contiguous() if a else torch.zeros(R,256);W=w[:,a:a+256].contiguous()
        q=(wt if wt is not None else 1/((W**2).mean(1)+1e-30)).contiguous().float();q=(q.view(-1,256)/q.view(-1,256).mean(1,True)).view(-1).contiguous()
        s=torch.zeros(R);o=torch.empty(R,256,dtype=torch.uint8);e=torch.empty(R,256);E4.enc4_rows(P(W),P(F),R,P(Mb),P(Db),P(LEV),P(s),P(o),P(e),P(q),2);Er[:,a:a+256]=e
    return Er
for l in (30,44):
    d=torch.load(f'g{l}.pt');doc=d['doc'];u=torch.unique(doc);y=d['y'].float();ho=torch.isin(doc,u[[1,5]]);tr=~ho
    for x in('up','gate'):
        g=d['g_'+x].float();w=T.w(f'blk.{l}.ffn_{x}.weight').float();rs=torch.arange(0,512)+2048;w=w[rs].contiguous()
        a=(g**2).sum(1);rr=(g[tr]**2).mean(0)[rs]
        G2=g[ho][:,rs]**2;Yh=y[ho];base=None
        def H(k):
            t=(a[tr]/a[tr].mean())**k;t=t/t.mean();q=y[tr]*t.sqrt()[:,None];return Fac([power(q.T@q/len(q),.5)])
        for nm_,k,wt in(('今のやり方',0,None),('行の誤差そのまま',0,torch.ones(512)),('行の重さ',0,rr),('行の重さ^0.5',0,rr**.5),('単語の重さ^0.25',.25,None),('単語^0.5',.5,None),('両方 (単語^0.25)',.25,rr),('両方 (単語^0.5)',.5,rr)):
            t=time.time();fc=H(k);e=encode(w,fc,wt);r=(Yh@e.T)**2;v=float((r*G2).sum());v2=float(((Yh@w.T)**2*G2).sum());p=float(r.sum()/((Yh@w.T)**2).sum())
            if base is None:base=v
            print(l,x,nm_,'答えへの影響 %.3f'%(v/base),'(割合 %.4f)'%(v/v2),'出力の誤差 %.4f'%p,'%.0f秒'%(time.time()-t),flush=True)
