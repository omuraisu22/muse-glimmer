# 部品 (FFN の中の 19,968個) ごとの効き方が、どれだけ一部に集まっているか。元のモデル、CPU、少しの文章
import os,sys,json,time
os.environ.update(RETUNE_ROOT='/home/claude/v160/rt',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_OUT='/home/claude/v160/rt/out',RETUNE_DATA='/mnt/user-data/uploads/C:--MuseWorkspace/loop/glimmer-data2.npz')
sys.path.insert(0,'/home/claude/muse-glimmer/src/pc')
import torch,numpy as np
import torch.nn.functional as F
torch.set_num_threads(2);torch.set_grad_enabled(False)
import glimmer_core as gc
from glimmer_core import Gguf,Docs,table,norms,rope,AT,FF
T8=Gguf(gc.Q8);z=np.load(gc.DATA)
ja=np.flatnonzero(z['cal_ja']);en=np.flatnonzero(~z['cal_ja']);pick=np.concatenate([ja[:5],en[:5]])
D=Docs(z,'cal',pick=pick);D.n=np.minimum(D.n,360)
D.b=[(np.array([i]),int(D.n[i])) for i in range(len(D.n))]
uni=np.unique(D.ids);X=[x.float() for x in D.embed(table([(T8,i) for i in uni],uni))]
rms=lambda x,e=1e-5:x*torch.rsqrt((x**2).mean(-1,keepdim=True)+e)
def dq(nm):
    d=T8.t[nm][0];s=T8.raw(nm).reshape(-1,34);o=torch.empty((len(s),32))
    for i in range(0,len(s),1<<20):
        c=torch.from_numpy(s[i:i+(1<<20)]);o[i:i+(1<<20)]=c[:,2:].contiguous().view(torch.int8).float()*c[:,:2].contiguous().view(torch.float16).float()
    return o.view(d[1],d[0])
t0=time.time();R={}
for l in range(52):
    g=norms(T8,l);nm=lambda x:f'blk.{l}.{x}.weight'
    w={x:dq(nm(x)) for x in AT}
    for k,x in enumerate(X):
        B,T=x.shape[:2];Y=rms(x)*g['attn_norm'];r=rope if g['rope'] else (lambda v:v)
        q=r(rms((Y@w['attn_q'].T).view(B,T,32,128).transpose(1,2))*g['attn_q_norm']);kk=r(rms((Y@w['attn_k'].T).view(B,T,2,128).transpose(1,2))*g['attn_k_norm']);v=(Y@w['attn_v'].T).view(B,T,2,128).transpose(1,2)
        o=F.scaled_dot_product_attention(q,kk.repeat_interleave(16,1),v.repeat_interleave(16,1),is_causal=True).transpose(1,2).reshape(B,T,4096)*torch.sigmoid(Y@w['attn_gate'].T)
        X[k]=x+rms(o@w['attn_output'].T,1e-8)*g['post_attention_norm']
    del w
    ys=[rms(x)*g['ffn_norm'] for x in X];Y=torch.cat([y[0] for y in ys])
    lang=torch.cat([torch.full((x.shape[1],),int(D.ja[i])) for i,x in enumerate(X)]);use=torch.cat([torch.arange(x.shape[1])>=60 for x in X]);half=torch.cat([torch.full((x.shape[1],),i%2) for i,x in enumerate(X)])
    w=dq(nm('ffn_gate'));G=Y@w.T;del w
    w=dq(nm('ffn_up'));U=Y@w.T;del w
    s=F.silu(G);A=s*U;w=dq(nm('ffn_down'));o=A@w.T;nd=(w**2).sum(0);del w
    om=1/(o**2).sum(-1)
    sg=torch.sigmoid(G);ds=sg+G*sg*(1-sg);J={}
    for nm_,sel in (('A',half==0),('B',half==1)):
        m=use&sel;wt=om[m][:,None]
        J[nm_]={'down':nd*(wt*A[m]**2).sum(0),'up':nd*(wt*s[m]**2).sum(0)*(U[m]**2).mean(0),'gate':nd*(wt*(ds[m]*U[m])**2).sum(0)*(G[m]**2).mean(0)}
        for f,n2 in ((1,'日'),(0,'英')):
            m2=m&(lang==f);wt=om[m2][:,None];J[nm_+n2]={'down':nd*(wt*A[m2]**2).sum(0),'up':nd*(wt*s[m2]**2).sum(0)*(U[m2]**2).mean(0),'gate':nd*(wt*(ds[m2]*U[m2])**2).sum(0)*(G[m2]**2).mean(0)}
    tot=sum(v/v.sum() for v in J['A'].values());r={}
    for x in ('gate','up','down'):
        own=J['A'][x].argsort(descending=True);com=tot.argsort(descending=True);f=lambda key,o_,p:float(J[key][x][o_[:int(p*19968)]].sum()/J[key][x].sum())
        r[x]=[[round(f('B',own,p),3) for p in (.1,.2,.32,.5)],[round(f('B',com,p),3) for p in (.1,.2,.32,.5)],[round(f('B日',own,.32),3),round(f('B英',own,.32),3)]]
    R[l]=r;print(l,'%.0f秒'%(time.time()-t0),{x:r[x] for x in r},flush=True)
    i=0
    for k,x in enumerate(X):
        T=x.shape[1];X[k]=x+rms(o[i:i+T],1e-8)[None]*g['post_ffw_norm'];i+=T
    json.dump(R,open('/home/claude/v160/conc.json','w'))
