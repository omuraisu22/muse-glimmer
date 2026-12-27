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
  if l<len(ST) and l not in REDO:
    c=ST[l];z=side(l);gw=K2(l,'gate');dT=z['d'].T.contiguous();c['sgb']=mksg(c)
    for i in range(0,n,BS):y=rms(Hf[i:i+BS])*fn;gg,a,kp=app(c,y,z,gw,dT,MID);Hf[i:i+BS]+=rms(out(c,y,z,a,kp,dT,MID),1e-8)*pn
    del c['sgb'],z,gw,dT,y,gg,a,kp;gc.collect();print(l,'再開',flush=True);continue
  ok=torch.ones(nk,Tn,dtype=torch.bool);ok[:,:4]=False;ok=ok.view(-1)
  Y=torch.empty((n,E),dtype=bf);Cx=torch.zeros(E,E)
  for i in range(0,n,BS):y=rms(Hf[i:i+BS])*fn;Y[i:i+BS]=y.to(bf);yb=Y[i:i+BS][ok[i:i+BS]].float();Cx+=yb.T@yb
  ev,V=torch.linalg.eigh(Cx/n);Pm=V.flip(1)[:,:RK].T.contiguous().clone();del Cx,V,ev
  z=side(l);gw=K2(l,'gate');dwn=(z['d'].float()*(z['out']*pn)[None]).norm(dim=1);s1=torch.zeros(NF);s2=torch.zeros(NF);G=[]
  for i in range(0,n,BS):
    y=Y[i:i+BS].float();gg=F.silu(lin(y,gw));u=lin(y*z['xin'],z['u']);kk=ok[i:i+BS];s1+=(u[kk]**2*gg[kk].abs()).sum(0);s2+=gg[kk].abs().sum(0);G.append(gg[::23].abs())
  sc=(s1/(s2+1e-6)).sqrt()*dwn
  G=[]
  for i in range(0,n,BS):G.append(F.silu(lin(Y[i:i+BS][ok[i:i+BS]][::23].float(),gw))*sc)
  thr=np.quantile(torch.cat(G).numpy().ravel(),[1-k for k in KS]).astype(np.float32);del G,gg,u
  # 1bitスケッチ
  G8=Q.W(f'blk.{l}.ffn_gate.weight').float();mu,cr=sketch(G8);ys=Y[4::9].float();wx=ys.pow(2).mean(0);wt=wx*cr**2;t=torch.empty(NF)
  for i in range(0,NF,2048):t[i:i+2048]=(((G8[i:i+2048]-mu)/cr).abs()*wt).sum(1)/wt.sum()
  del G8;c=dict(sc=sc,thr=thr,mu=mu,cr=cr,t=t,wx=wx,P=Pm);c['sgb']=mksg(c)
  del ys
  # silu(g)*sc>=thr となる g の下限
  gt=torch.stack([torch.full((NF,),float(q)) for q in thr])/sc.clamp_min(1e-12);v=gt.clone().clamp_min(1.)
  for _ in range(60):v=gt*(1+torch.exp(-v))
  c['gt']=v;N0=torch.zeros(NF);D1=torch.zeros(NF);D2=torch.zeros(NF)
  for i in range(0,n,BS):  # 本当に大きいときに、見積もりがどれだけずれるか
    y=Y[i:i+BS][ok[i:i+BS]].float();g=lin(y,gw);d=lin(y*cr,c['sgb'])+(y@mu)[:,None]-g;k=g>=v[-1];N0+=k.sum(0);D1+=(d*k).sum(0);D2+=(d*d*k).sum(0)
  del g,d,k;m0=D1.sum()/N0.sum();v0=D2.sum()/N0.sum()-m0**2;md=(D1+5*m0)/(N0+5);sd=((D2+5*(v0+m0**2))/(N0+5)-md**2).clamp_min(v0*.05).sqrt();bi=-md
  c['bi']=bi;c['sd']=sd;c['tau']=v-bi-MG*sd
  c1=torch.zeros(len(KS),NF);c2=torch.zeros(len(KS),NF);dT=None
  for i in range(0,n,BS):
    y=Y[i:i+BS][ok[i:i+BS]].float()
    for k in range(len(KS)):
      gg,a,kp=app(c,y,z,gw,None,k);c1[k]+=(a*~kp).sum(0);c2[k]+=(~kp).sum(0)
  mc=c1/(c2+3);c['mc']=mc;del gg,a,kp,y;gc.collect()
  dT=z['d'].T.contiguous();q8=[Q.W(f'blk.{l}.ffn_{x}.weight') for x in('gate','up','down')]
  ZZ=torch.zeros(RK+1,RK+1);ZR=torch.zeros(len(KS),RK+1,E);w=(z['out']*pn)
  for i in range(0,n,BS):
    y=Y[i:i+BS][ok[i:i+BS]].float();Tg=lin(F.silu(lin(y,q8[0]))*lin(y,q8[1]),q8[2])/z['out'];cw=1/((Tg*w)**2).mean(1).sqrt();zz=torch.cat((y@Pm.T,torch.ones(len(y),1)),1)*cw[:,None];ZZ+=zz.T@zz
    for k in range(len(KS)):
      gg,a,kp=app(c,y,z,gw,dT,k);ZR[k]+=zz.T@((Tg-lin((a-mc[k])*kp,dT))*cw[:,None])
  del q8
  lam=ZZ.diagonal()[:RK].mean()*.01;reg=torch.eye(RK+1)*lam;reg[RK,RK]=0;M=torch.linalg.solve(ZZ+reg,ZR.permute(1,0,2).reshape(RK+1,-1)).view(RK+1,len(KS),E).permute(1,0,2).contiguous();c['M']=M;us=0;ca=0
  for i in range(0,n,BS):
    y=Y[i:i+BS].float();gg,a,kp=app(c,y,z,gw,dT,MID);us+=float(kp[ok[i:i+BS]].float().sum());Hf[i:i+BS]+=rms(out(c,y,z,a,kp,dT,MID),1e-8)*pn
    if i<BS*4:ca+=float(((lin(y*cr,c['sgb'])+(y@mu)[:,None])>=c['tau'][MID]).float().mean())/4
  del c['sgb'];ST.__setitem__(l,c) if l<len(ST) else ST.append(c);torch.save(ST,'cal3.pt');del Y,z,dT,gw,a,gg,kp,y,Tg,c;gc.collect()
  print(l,'%.0f秒 使用%.3f 候補%.3f'%(time.time()-t0,us/n/NF,ca),flush=True)
