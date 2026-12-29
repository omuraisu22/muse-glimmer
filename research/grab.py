import sys,time,os;sys.path.insert(0,'/home/claude/v8')
import torch,numpy as np
from glimmer_core import *
import glimmer_learn as gl
from glimmer_learn import Lin0,layer
torch.set_num_threads(2);torch.set_grad_enabled(False)
LS=(30,44);SV='/home/claude/v9/';z=np.load(DATA);T8=Gguf(Q8);keep=z['keep']
n=z['cal_n'];ja=z['cal_ja'];ok=np.where((n>250)&(n<520))[0];pk=np.concatenate([[i for i in ok if ja[i]][:4],[i for i in ok if not ja[i]][:4]]).astype(int);print(pk,n[pk],flush=True)
D=Docs(z,'cal',2,pk);uni=np.unique(D.ids);X=D.embed(table([(T8,i) for i in uni],uni));n_=0
nm=lambda l,x:f'blk.{l}.{x}.weight';t0=time.time()
W=lambda l,N:{x:T8.w(nm(l,x)).to(BF) for x in N}
for l in range(LAYERS):
    g=norms(T8,l)
    for kind,N in(('att',AT),('ffn',FF)):
        w=W(l,N)
        for k in range(len(X)):
            if l>=LS[0]:torch.save(X[k],SV+f'h-{l}-{kind}-{k}.pt')
            X[k]=layer(kind,X[k].float(),g,w,{}).to(BF)
        del w
    if l%4==0:print('前',l,round(time.time()-t0),flush=True)
O=head(T8,keep);on=T8.w('output_norm.weight');G=[]
torch.manual_seed(0)
for k,(i,L) in enumerate(D.b):
    pt=torch.arange(L)[None];mk=(pt>=torch.as_tensor(D.p[i])[:,None]-1)&(pt<torch.as_tensor(D.n[i])[:,None]-1)
    xs=X[k][mk].float();gz=[]
    for a in range(0,len(xs),256):
        with torch.enable_grad():
            u=xs[a:a+256].detach().requires_grad_();q=logp(lin(rms(u)*on,O));y=torch.multinomial(q.detach().exp(),1);gz.append(torch.autograd.grad(q.gather(1,y).sum(),u)[0])
    gx=torch.zeros_like(X[k],dtype=torch.float32);gx[mk]=torch.cat(gz);G.append(gx)
torch.save(G,SV+'G.pt');del O,X;print('頭',round(time.time()-t0),flush=True)
import gc,ctypes;gc.collect();ctypes.CDLL('libc.so.6').malloc_trim(0)
for l in reversed(range(LS[0],LAYERS)):
    g=norms(T8,l)
    for kind,N in(('ffn',FF),('att',AT)):
        w=W(l,N);S=[]
        for k in range(len(G)):
            f=SV+f'h-{l}-{kind}-{k}.pt';HH=torch.load(f)
            with torch.enable_grad():
                x=HH.float().requires_grad_()
                if kind=='ffn':
                    y=rms(x)*g['ffn_norm'];ga,u=Lin0.apply(y,w['ffn_gate']),Lin0.apply(y,w['ffn_up']);h=F.silu(ga)*u;d=Lin0.apply(h,w['ffn_down']);o=x+rms(d,1e-8)*g['post_ffw_norm'];v=[x,ga,u,d]
                else:o=layer(kind,x,g,w,{});v=[x]
            r=torch.autograd.grad(o,v,G[k]);G[k]=r[0];os.remove(f)
            if kind=='ffn' and l in LS:
                m=D.use(k,0);S.append([q.detach()[m].half() if j<2 else q.detach()[m] for j,q in enumerate((y,h))]+[q[m] for q in r[1:]]+[torch.as_tensor(D.ids[D.b[k][0],:D.b[k][1]]*0+D.b[k][0][:,None])[m]])
        if S:
            c=[torch.cat(q) for q in zip(*S)];sc=max(float(q.abs().max()) for q in c[2:5]);torch.save(dict(y=c[0],h=c[1],g_gate=(c[2]/sc).float().to(BF),g_up=(c[3]/sc).to(BF),g_down=(c[4]/sc).to(BF),doc=c[5]),SV+f'g{l}.pt')
        del w,S;gc.collect();ctypes.CDLL('libc.so.6').malloc_trim(0)
    if l%4==0:print('後',l,round(time.time()-t0),flush=True)
print('終わり',round(time.time()-t0))
