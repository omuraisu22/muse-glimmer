import gc
exec(open('pre.py').read().replace("seqc.json","seqc2.json"))
exec(open('q2.py').read().split("def side(l)")[0].split("exec(open('pre.py').read())")[1])
exec("def side(l)"+open('q2.py').read().split("def side(l)")[1].split("h=emb(S)")[0])
from q8mod import run8 as Q
REDO=set();KS=[.04,.06,.10];MID=1;RK=512;MG=1.5;E=6656;BS=1344
hc=emb(Cal);ST=torch.load('cal3.pt',weights_only=False) if os.path.exists('cal3.pt') else []
for l in range(NL):
  t0=time.time();g={n:W(f'blk.{l}.{n}.weight') for n in('attn_norm','attn_q','attn_k','attn_v','attn_q_norm','attn_k_norm','attn_gate','attn_output','post_attention_norm','ffn_norm','post_ffw_norm')}
  for i in range(0,nk,10):hc[i:i+10]=attn(hc[i:i+10],g)
  fn,pn=g['ffn_norm'],g['post_ffw_norm'];del g;Hf=hc.view(-1,E);n=len(Hf)
  def sketch(G):
    mu=G.mean(0);cr=(G-mu).pow(2).mean(0).sqrt();return mu,cr
  def app(c,y,z,gw,dT,k):
    gg=F.silu(lin(y,gw));sc_=gg*c['sc'];est=lin(y*c['cr'],c['sgb'])+(y@c['mu'])[:,None];kp=(sc_>=float(c['thr'][k]))&(est>=c['tau'][k]);a=gg*lin(y*z['xin'],z['u']);return gg,a,kp
  def out(c,y,z,a,kp,dT,k):return (lin((a-c['mc'][k])*kp,dT)+(y@c['P'].T)@c['M'][k][:RK]+c['M'][k][RK])*z['out']
  def mksg(c):
    G=Q.W(f'blk.{l}.ffn_gate.weight').float();r=torch.empty((NF,E),dtype=bf)
    for i in range(0,NF,2048):r[i:i+2048]=(((G[i:i+2048]-c['mu'])/c['cr']>=0).float().mul_(2).sub_(1)*c['t'][i:i+2048,None]).to(bf)
    return r
  if True:
    c=ST[l];z=side(l);gw=K2(l,'gate');dT=z['d'].T.contiguous();c['sgb']=mksg(c)
    if l>=len(torch.load('cols.pt',weights_only=False)):
      ok=torch.ones(nk,Tn,dtype=torch.bool);ok[:,:4]=False;ok=ok.view(-1);DS=[1024,1536,2048,2560,3072,3584,4096,4608,5120,5632,6656];nd=len(DS)
      wt=(c['wx'].float()*c['cr'].float()**2);od=wt.argsort(descending=True);G8=Q.W(f'blk.{l}.ffn_gate.weight').float();tD=torch.empty(nd,NF);sgn=torch.empty((NF,E),dtype=bf)
      for i in range(0,NF,2048):
        q=((G8[i:i+2048]-c['mu'])/c['cr'])[:,od];sgn[i:i+2048]=((q>=0).float()*2-1).to(bf);cs=(q.abs()*wt[od]).cumsum(1);cw=wt[od].cumsum(0)
        for j,D in enumerate(DS):tD[j,i:i+2048]=cs[:,D-1]/cw[D-1]
      del G8,q,cs;v=c['gt'];sel=torch.arange(n)[ok][l%4::4];N0=torch.zeros(NF);D1=torch.zeros(nd,NF);D2=torch.zeros(nd,NF);ests=[]
      for i in range(0,len(sel),BS):
        y=rms(Hf[sel[i:i+BS]])*fn;g=lin(y,gw);k=(g>=v[-1]);N0+=k.sum(0);xs=(y*c['cr'])[:,od];ba=(y@c['mu'])[:,None];sm=torch.zeros(len(y),NF);pv=0
        sv=i<BS*2
        if sv:gs=g[::9]>=v[0]
        E_=[]
        for j,D in enumerate(DS):
          sm+=lin(xs[:,pv:D],sgn[:,pv:D]);pv=D;e=ba+sm*tD[j];d=(e-g)*k;D1[j]+=d.sum(0);D2[j]+=(d*d).sum(0)
          if sv:E_.append(e[::9].to(bf))
        if sv:ests.append((gs,E_))
      bi=torch.empty(nd,NF);sd=torch.empty(nd,NF);res=[]
      for j in range(nd):
        m0=D1[j].sum()/N0.sum();v0=D2[j].sum()/N0.sum()-m0**2;md=(D1[j]+5*m0)/(N0+5);sd[j]=((D2[j]+5*(v0+m0**2))/(N0+5)-md**2).clamp_min(v0*.05).sqrt();bi[j]=-md
        for mg in(1.0,1.5):
          ta=v[0]-bi[j]-mg*sd[j];cf=np.mean([float((E_[j].float()>=ta).float().mean()) for gs,E_ in ests]);rc=sum(float(((E_[j].float()>=ta)&gs).sum()) for gs,E_ in ests)/sum(float(gs.sum()) for gs,E_ in ests)
          res.append((DS[j],mg,round(cf,4),round(rc,4),round(DS[j]/E*16.6+cf*NF*E*.328/1e6,2)))
      CO=torch.load('cols.pt',weights_only=False) if l else [];CO.append(dict(od=od,tD=tD,bi=bi,sd=sd,DS=DS,res=res));torch.save(CO,'cols.pt')
      for r in res:print('  ',l,r,flush=True)
      del sgn,sm,xs,ests,E_,g,k,d,e;gc.collect()
    for i in range(0,n,BS):y=rms(Hf[i:i+BS])*fn;gg,a,kp=app(c,y,z,gw,dT,MID);Hf[i:i+BS]+=rms(out(c,y,z,a,kp,dT,MID),1e-8)*pn
    del c['sgb'],z,gw,dT,y,gg,a,kp;gc.collect();print(l,'再開',flush=True);continue
