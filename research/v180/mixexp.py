import sys,time,numpy as np,torch
torch.set_grad_enabled(False);torch.set_num_threads(2);E=6656;l=int(sys.argv[1]);R=int(sys.argv[2]) if len(sys.argv)>2 else 1024;D='/home/claude/v180/mix/';BF=torch.bfloat16
def mm(f):v=np.memmap(D+f,np.int16,'r+').reshape(-1,E);return torch.from_numpy(v).view(BF)
Y,Rr=mm(f'{l}-0.y'),mm(f'{l}-0.r');T=torch.load(D+f'{l}-0.pt');V=torch.load(D+f'{l}-1.pt');YV=mm(f'{l}-1.y').float();pn=torch.load(D+f'{l}-pn.pt');a=T['a'];n=len(a);ja,jv=T['ja'],V['ja'];print('学習',n,'日本語',int(ja.sum()),'確認',len(YV),int(jv.sum()),flush=True)
rms=lambda x,e=1e-8:x*torch.rsqrt((x**2).mean(-1,keepdim=True)+e)
tv,kv=V['t'].float(),V['k'].float();A_=rms(tv)*pn;den=(A_**2).sum(1)
def err(rest):e=((A_-rms(kv+rest)*pn)**2).sum(1);return float(e.sum()/den.sum()),float(e[jv].sum()/den[jv].sum()),float(e[~jv].sum()/den[~jv].sum())
def stats(ix):
    S,C=torch.zeros(E,E),torch.zeros(E,E);sy,sr=torch.zeros(E),torch.zeros(E);sw=0.
    for i in range(0,len(ix),4096):
        j=ix[i:i+4096];w=a[j][:,None];y,r=Y[j].float()*w,Rr[j].float()*w;S.addmm_(y.T,y);C.addmm_(y.T,r);sy+=(y*w).sum(0);sr+=(r*w).sum(0);sw+=float((w*w).sum())
    return [S,C,sy,sr,sw]
def fit(s,al=.03):
    S,C,sy,sr,sw=s;my,mr=sy/sw,sr/sw;S=S-torch.outer(sy,my);C=(C-torch.outer(sy,mr))*pn;d=S.diagonal().mean();S/=d;C/=d;S.diagonal().add_(al)
    L=torch.linalg.cholesky(S);del S;U=torch.linalg.solve_triangular(L,C,upper=False);del C
    Q=torch.linalg.qr(torch.randn(E,R+96))[0]
    for _ in range(3):Q=torch.linalg.qr(U.T@(U@Q))[0]
    W=U@Q;ev,v=torch.linalg.eigh(W.T@W);v=v.flip(1)[:,:R];Vr=Q@v;B=torch.linalg.solve_triangular(L.T,W@v,upper=True);return B,Vr.T/pn,my,mr
app=lambda f,y:((y-f[2])@f[0])@f[1]+f[3]
t0=time.time();G=stats(torch.arange(n));f0=fit(G);print('全部で1つ R%d'%R,['%.4f'%v for v in err(app(f0,YV))],'見積もりなし',['%.4f'%v for v in err(G[3]/G[4])],'%.0f秒'%(time.time()-t0),flush=True)
# 種類分け: 大きさをそろえた y を、主な256方向に縮めて k-means
nz=lambda y:y/y.norm(dim=1,keepdim=True)
Q=torch.linalg.qr(torch.randn(E,300))[0]
for _ in range(4):Q=torch.linalg.qr(G[0]@Q)[0]
ev,v=torch.linalg.eigh(Q.T@(G[0]@Q));Pc=Q@v.flip(1)[:,:256]
Z=torch.cat([nz(Y[i:i+8192].float())@Pc for i in range(0,n,8192)]);ZV=nz(YV)@Pc
def kmeans(C,it=25):
    g=torch.Generator().manual_seed(0);X=Z[torch.randperm(n,generator=g)[:60000]];c=X[:1]
    for _ in range(C-1):d=torch.cdist(X,c).min(1)[0]**2;c=torch.cat((c,X[torch.multinomial(d,1,generator=g)]))
    for _ in range(it):
        s=torch.cdist(X,c).argmin(1)
        for j in range(C):
            if (s==j).any():c[j]=X[s==j].mean(0)
    return c
def run(tag,s,sv,taus=(.1,.5)):
    C=int(s.max())+1;out={t:torch.zeros_like(kv) for t in taus};t0=time.time()
    for j in range(C):
        ix=(s==j).nonzero()[:,0];q=stats(ix) if len(ix) else None
        for t in taus:
            k=t*max(len(ix),n/C/4)/n;m=[a_*k+(b_ if q else 0) for a_,b_ in zip(G,q or G)];f=fit(m);w=sv==j
            if w.any():out[t][w]=app(f,YV[w])
    print(tag,'まとまりの大きさ',torch.bincount(s,minlength=C).tolist()[:16],{t:['%.4f'%v for v in err(o)] for t,o in out.items()},'%.0f秒'%(time.time()-t0),flush=True)
run('日本語か',ja.long(),jv.long())
for C in (4,8,16):
    c=kmeans(C);run(f'種類{C}',torch.cdist(Z,c).argmin(1),torch.cdist(ZV,c).argmin(1))
