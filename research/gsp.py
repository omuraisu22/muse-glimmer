# 試算: GPUの層 (11〜51) でも「ゲートを計算 → 強く働く部品だけ up/down を計算」にしたら、賢さはどれだけ落ちるか。土台は今のV110
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
import gc
from q8mod import run8 as Q
E=6656;NC=4;C_=Cal[4:4+NC*3:3];GN=('attn_norm','attn_q','attn_k','attn_v','attn_q_norm','attn_k_norm','attn_gate','attn_output','post_attention_norm','ffn_norm','post_ffw_norm')
CO=[('11-51層 上位50%',lambda l:.5),('11-51層 上位33%',lambda l:.33),('11-51層 上位20%',lambda l:.2),('11-40層だけ 上位33%',lambda l:.33 if l<41 else 1.)];nc=len(CO)
mask=(torch.arange(Tn)[None]>=torch.tensor([s['p'] for s in S])[:,None]).reshape(-1);SF='gsp_st.pt'
if os.path.exists(SF):l0,hc,hs=torch.load(SF)
else:l0=0;hc=emb(C_).to(bf);hs=[emb(S).to(bf)]
lg=open('gsp.log','a')
def say(*a):print(*a,flush=True);print(*a,file=lg,flush=True)
for l in range(l0,52):
  t0=time.time();g={x:W(f'blk.{l}.{x}.weight') for x in GN};fn,pn=g['ffn_norm'],g['post_ffw_norm']
  if l==NL and len(hs)==1:hs=[hs[0].clone() for _ in CO]
  for h in [hc]+hs:h[:]=attn(h.float(),g).to(bf)
  G8,U8,D8=[(K2(l,x) if l<12 else W(f'blk.{l}.ffn_{x}.weight')) for x in('gate','up','down')]
  y=rms(hc.view(-1,E).float())*fn;gg=F.silu(lin(y,G8));u=lin(y,U8);a=gg*u;inf=[]
  if l>=NL:
    dn=(D8.float()*pn[:,None]).norm(dim=0);sc=((u*u*gg.abs()).sum(0)/(gg.abs().sum(0)+1e-6)).sqrt()*dn;s=gg.abs()*sc;v=s.flatten()[::7];TH=[]
    for nm,f in CO:
      fr=f(l)
      if fr>=1:TH.append(None);continue
      th=float(v.kthvalue(max(1,int(len(v)*(1-fr))))[0]);kp=s>=th;mu=(a*~kp).sum(0)/((~kp).sum(0)+3);TH.append((th,mu))
  hc=(hc.view(-1,E).float()+rms(lin(a,D8),1e-8)*pn).to(bf).view(hc.shape);del u,a,y,gg
  for k in range(len(hs)):
    x=hs[k].view(-1,E)
    for i in range(0,len(x),1344):
      y=rms(x[i:i+1344].float())*fn;gg=F.silu(lin(y,G8));a=gg*lin(y,U8);o=lin(a,D8)
      if l>=NL and TH[k]:
        th,mu=TH[k];m=mask[i:i+1344]
        if m.any():
          kp=gg[m].abs()*sc>=th;q=lin(torch.where(kp,a[m],mu),D8)
          if i==0:inf.append((k,round(float(kp.float().mean()),3),round(float((((rms(q)-rms(o[m]))*pn)**2).sum()/((rms(o[m])*pn)**2).sum()),3)))
          o[m]=q
      x[i:i+1344]=(x[i:i+1344].float()+rms(o,1e-8)*pn).to(bf)
  del G8,U8,D8,g,gg,a,o,y;gc.collect()
  if l%3==2 or l==51:torch.save((l+1,hc,hs),'gsp_st.t');os.replace('gsp_st.t',SF)
  say(l,'%.0f秒'%(time.time()-t0),'(条件, 計算した割合, この層の出力のずれ)',inf)
on=W('output_norm.weight');del hc;gc.collect();O=Q.W('output.weight');R=np.zeros((nc,nq,3))
for s in range(nq):
  p=S[s]['p'];tg=torch.tensor(S[s]['ids'][p:]);b=F.log_softmax(torch.load(f'ref_seqq.json_{s}.pt').float(),-1)
  for k in range(nc):q=F.log_softmax(20*torch.tanh(lin(rms(hs[k][s,p-1:Tn-1].float())*on,O)*0.1961161345243454/20),-1);R[k,s]=[float((b.exp()*(b-q)).sum(-1).mean()),float((q.argmax(-1)==b.argmax(-1)).float().mean()),float(-q.gather(1,tg[:,None]).mean())]
for k in range(nc):say('結果 %-24s KLD 日%.4f 英%.4f | 一致 日%.1f 英%.1f'%(CO[k][0],R[k,:6,0].mean(),R[k,6:,0].mean(),100*R[k,:6,1].mean(),100*R[k,6:,1].mean()))
say('くらべる相手 (V110, 全部計算) KLD 日.358 英.279 | 一致 日77.3 英78.6')
