from q4 import *
l=int(sys.argv[1]);J=torch.load(D+f'y-{l}.pt');y=J['y'].float();pn=J['pn'].float();enc=rmk.Enc();SG=rmk.SG[E]
t=lab.had(y*SG,1);tr,te=t[:5120],t[5120:];eb=(t**2).mean(0).view(-1,128).mean(1);print(l,'層 回転した入力の 128個ごとの大きさ: 最大',[round(float(v),2) for v in eb.sort(descending=True)[0][:6]],'中央',round(float(eb.median()),3),'最小',round(float(eb.min()),3),' 一番大きい値',round(float(t.abs().max()),1),'99.99%',round(float(t.abs().flatten()[::37].kthvalue(int(len(t.flatten()[::37])*.9999))[0]),2))
H=tr.T@tr/len(tr);R=torch.arange(0,19968,39)[:512]  # 行は一部だけ
def near1(v,b):
    return near(v,b)
def gptq(W,H,b,damp=.05,blk=128):  # 行ごとの倍率つき b bit。うしろ (大事でない) → 前の順でなく、ふつうの順
    n=len(H);d=H.diagonal();Hd=H+damp*d.mean()*torch.eye(n);o=d.view(-1,128).mean(1).argsort(descending=True);p=(o[:,None]*128+torch.arange(128)).reshape(-1);Hd=Hd[p][:,p];W=W[:,p].clone();U=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd)),upper=True);hi=2**(b-1);mx=W.abs().amax(1);best=None
    for k in range(20):
        s=mx*(.2+.85*k/19)/(hi-.5);q=(W/s[:,None]-.5).round().clamp(-hi,hi-1)+.5;e=((q*s[:,None]-W)**2).sum(1);best=(e,s) if best is None else (torch.minimum(e,best[0]),torch.where(e<best[0],s,best[1]))
    s=best[1];Q=torch.empty_like(W)
    for i in range(0,n,blk):
        j=min(n,i+blk);Wb=W[:,i:j].clone();Er=torch.empty_like(Wb)
        for c in range(j-i):
            w=Wb[:,c];q=((w/s-.5).round().clamp(-hi,hi-1)+.5)*s;Q[:,i+c]=q;e=(w-q)/U[i+c,i+c];Wb[:,c:]-=e[:,None]*U[i+c,i+c:j];Er[:,c]=e
        W[:,j:]-=Er@U[i:j,j:]
    r=torch.empty_like(Q);r[:,p]=Q;return r
def rtn(W,b):
    hi=2**(b-1);mx=W.abs().amax(1);best=None
    for k in range(20):
        s=mx*(.2+.85*k/19)/(hi-.5);q=((W/s[:,None]-.5).round().clamp(-hi,hi-1)+.5)*s[:,None];e=((q-W)**2).sum(1);best=(e,q) if best is None else (torch.minimum(e,best[0]),torch.where((e<best[0])[:,None],q,best[1]))
    return best[1]

def gptq1(W,H,lv,damp=.05,blk=128,sc=None):  # lv: 使える値 (行の倍率を掛ける前)
    lv=torch.tensor(lv);n=len(H);d=H.diagonal();Hd=H+damp*d.mean()*torch.eye(n);o=d.view(-1,128).mean(1).argsort(descending=True);p=(o[:,None]*128+torch.arange(128)).reshape(-1);Hd=Hd[p][:,p];W=W[:,p].clone();U=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd)),upper=True);rm=W.pow(2).mean(1).sqrt()
    f=lambda v,s:lv[((v/s)[...,None]-lv).abs().argmin(-1)]*s
    best=None
    for k in range(24):
        s=rm*(.3+1.7*k/23)/lv.abs().max();e=torch.cat([((f(W[i:i+64],s[i:i+64,None])-W[i:i+64])**2).sum(1) for i in range(0,len(W),64)]);best=(e,s) if best is None else (torch.minimum(e,best[0]),torch.where(e<best[0],s,best[1]))
    s=best[1]*(sc or 1);Q=torch.empty_like(W)
    for i in range(0,n,blk):
        j=min(n,i+blk);Wb=W[:,i:j].clone();Er=torch.empty_like(Wb)
        for c in range(j-i):
            w=Wb[:,c];q=f(w,s);Q[:,i+c]=q;e=(w-q)/U[i+c,i+c];Wb[:,c:]-=e[:,None]*U[i+c,i+c:j];Er[:,c]=e
        W[:,j:]-=Er@U[i:j,j:]
    r=torch.empty_like(Q);r[:,p]=Q;return r
R=R[:256]
for x in('ffn_gate','ffn_up'):
    g=lab.had(load8(l,x)[R]*SG,1);gh=lab.had(rmk.reopen(enc,D+f'v170-{l}-{x[4:]}.pt')[R].float()*SG,1);d=g-gh;v=(te@g.T).var(0).mean();z=lambda e:round(100*float(((te@e.T)**2).mean()/v),3)
    print(x,'GPU のずれ 答えの',z(d),'%',flush=True)
    for n,lv in(('1bit ±1',(-1.,1.)),('1.58bit -1 0 1',(-1.,0.,1.)),('2bit',(-1.5,-.5,.5,1.5))):
        for sc in(.8,1.,1.25):
            q=gptq1(d,H,lv,sc=sc);print(f'  {n} 倍率×{sc}: 答え {z(d-q)}%',flush=True)
