# 試算2: 部品しぼり (4%+見積もり512) を何層目まで使えるか。土台は元のモデル (Q8_0)。同じ計算の間は状態を共有する
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
import gc
from q8mod import run8 as Q
E=6656;NC=16;C_=Cal[4:4+NC*3:3];GN=('attn_norm','attn_q','attn_k','attn_v','attn_q_norm','attn_k_norm','attn_gate','attn_output','post_attention_norm','ffn_norm','post_ffw_norm')
CO=[('0-10層',11),('0-15層',16),('0-20層',21)];nc=len(CO);kf,rk=.04,512;LM=max(n for _,n in CO);SF='split2_st.pt'
mask=(torch.arange(Tn)[None]>=torch.tensor([s['p'] for s in S])[:,None]).reshape(-1)
if os.path.exists(SF):l0,hc,hs=torch.load(SF)
else:l0=0;hc=emb(C_).to(bf);hs=[[list(range(nc)),emb(S).to(bf)]]
lg=open('split2.log','a')
def say(*a):print(*a,flush=True);print(*a,file=lg,flush=True)
for l in range(l0,52):
  t0=time.time();g={x:(Q.W if x.startswith('attn_') and 'norm' not in x else W)(f'blk.{l}.{x}.weight') for x in GN};fn,pn=g['ffn_norm'],g['post_ffw_norm']
  nx=[]
  for ks,h in hs:
    a_=[k for k in ks if l<CO[k][1]];b_=[k for k in ks if l>=CO[k][1]]
    if a_ and b_:nx+=[[a_,h],[b_,h.clone()]]
    else:nx.append([ks,h])
  hs=nx
  for h in ([hc] if l<LM else [])+[h for _,h in hs]:
    for i in range(0,len(h),8):h[i:i+8]=attn(h[i:i+8].float(),g).to(bf)
  G8,U8,D8=[Q.W(f'blk.{l}.ffn_{x}.weight') for x in('gate','up','down')];inf=[]
  if l<LM:
    dn=(D8.float()*pn[:,None]).norm(dim=0);HC=hc.view(-1,E);BB=1792;s1=torch.zeros(NF);s2=torch.zeros(NF)
    for i in range(0,len(HC),BB):y=rms(HC[i:i+BB].float())*fn;gg=F.silu(lin(y,G8));u=lin(y,U8);s1+=(u*u*gg.abs()).sum(0);s2+=gg.abs().sum(0)
    sc=(s1/(s2+1e-6)).sqrt()*dn;v=[]
    for i in range(0,len(HC),BB):v.append((F.silu(lin((rms(HC[i:i+BB].float())*fn)[::5],G8))*sc).flatten())
    v=torch.cat(v);thr=float(v.kthvalue(int(len(v)*(1-kf)))[0]);del v
    a1=torch.zeros(NF);a2=torch.zeros(NF);Yb=[];Ob=[]
    for i in range(0,len(HC),BB):
      y=rms(HC[i:i+BB].float())*fn;gg=F.silu(lin(y,G8));a=gg*lin(y,U8);kp=gg*sc>=thr;a1+=(a*~kp).sum(0);a2+=(~kp).sum(0);Yb.append(y.to(bf));Ob.append(lin(a,D8).to(bf))
    mu=a1/(a2+3);Y=torch.cat(Yb).float();P_=torch.pca_lowrank(Y,q=rk,center=False,niter=2)[2];ZZ=torch.zeros(rk+1,rk+1);ZR=torch.zeros(rk+1,E);del Y
    for i in range(0,len(HC),BB):
      y=Yb[i//BB].float();o=Ob[i//BB].float();gg=F.silu(lin(y,G8));kp=gg*sc>=thr;r=o-lin((gg*lin(y,U8)-mu)*kp,D8);w=1/((o*pn)**2).mean(1,keepdim=True).sqrt();Z=torch.cat((y@P_,torch.ones(len(y),1)),1)*w;ZZ+=Z.T@Z;ZR+=Z.T@(r*w);HC[i:i+BB]=(HC[i:i+BB].float()+rms(o,1e-8)*pn).to(bf)
    lam=ZZ.diagonal()[:-1].mean()*.01;R=torch.eye(rk+1)*lam;R[-1,-1]=0;M_=torch.linalg.solve(ZZ+R,ZR);del Yb,Ob,ZZ,ZR
  for ks,h in hs:
    x=h.view(-1,E)
    for i in range(0,len(x),1344):
      y=rms(x[i:i+1344].float())*fn;gg=F.silu(lin(y,G8));a=gg*lin(y,U8);o=lin(a,D8);m=mask[i:i+1344]
      if l<CO[ks[0]][1] and m.any():
        kp=gg[m]*sc>=thr;q=lin((a[m]-mu)*kp,D8)+(y[m]@P_)@M_[:-1]+M_[-1]
        if i==0:inf.append((ks,round(float(kp.float().mean()),4),round(float((((rms(q)-rms(o[m]))*pn)**2).sum()/((rms(o[m])*pn)**2).sum()),3)))
        o[m]=q
      x[i:i+1344]=(x[i:i+1344].float()+rms(o,1e-8)*pn).to(bf)
  del G8,U8,D8,g,gg,a,o,y;gc.collect()
  if l%3==2 or l==51:torch.save((l+1,hc,hs),'split2_st.t');os.replace('split2_st.t',SF)
  say(l,'%.0f秒'%(time.time()-t0),inf)
  if l==51:sys.exit() if not os.environ.get('FIN') else None
on=W('output_norm.weight');del hc;gc.collect();O=Q.W('output.weight');R=np.zeros((nc,nq,2))
for s in range(nq):
  p=S[s]['p'];b=F.log_softmax(torch.load(f'ref_seqq.json_{s}.pt').float(),-1)
  for ks,h in hs:q=F.log_softmax(20*torch.tanh(lin(rms(h[s,p-1:Tn-1].float())*on,O)*0.1961161345243454/20),-1);R[ks[0],s]=[float((b.exp()*(b-q)).sum(-1).mean()),float((q.argmax(-1)==b.argmax(-1)).float().mean())]
for k in range(nc):say('結果 %s に部品しぼり: KLD 日%.4f 英%.4f | 一致 日%.1f 英%.1f'%(CO[k][0],R[k,:6,0].mean(),R[k,6:,0].mean(),100*R[k,:6,1].mean(),100*R[k,6:,1].mean()))
