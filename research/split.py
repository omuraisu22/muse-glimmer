# 試算: 「層を丸ごとCPUへ」と「各層でよく働く部品をGPU、残りをCPU」で、賢さの落ち方がどう違うか。
# 土台は元のモデル (Q8_0) そのもの。質問の部分は全部計算、答えの部分だけ部品をしぼる。最後の答えのずれで比べる
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
import gc
from q8mod import run8 as Q
E=6656;NC=16;C_=Cal[4:4+NC*3:3];GN=('attn_norm','attn_q','attn_k','attn_v','attn_q_norm','attn_k_norm','attn_gate','attn_output','post_attention_norm','ffn_norm','post_ffw_norm')
# 名前, 対象の層, CPUに置く部品の割合, 1単語で計算する部品の割合(全部品に対して), 線形の見積もりの次元
CO=[('A 0-26層を丸ごとCPU 4%+見積もり512',range(27),1.,.04,512),('B 全52層で52%をCPU 4%',range(52),.52,.04,0),('B2 全52層で52%をCPU 2%',range(52),.52,.02,0),('C 0-32層で1/3をCPU 2%',range(33),1/3,.02,0)];nc=len(CO)
mask=(torch.arange(Tn)[None]>=torch.tensor([s['p'] for s in S])[:,None])
if os.path.exists('split_st.pt'):l0,hc,hs=torch.load('split_st.pt')
else:l0=0;hc=emb(C_).to(bf);e=emb(S).to(bf);hs=[e.clone() for _ in CO]
lg=open('split.log','a')
def say(*a):print(*a,flush=True);print(*a,file=lg,flush=True)
for l in range(l0,52):
  t0=time.time();g={x:(Q.W if x.startswith('attn_') and 'norm' not in x else W)(f'blk.{l}.{x}.weight') for x in GN};fn,pn=g['ffn_norm'],g['post_ffw_norm']
  for h in [hc]+hs:
    for i in range(0,len(h),8):h[i:i+8]=attn(h[i:i+8].float(),g).to(bf)
  G8,U8,D8=[Q.W(f'blk.{l}.ffn_{x}.weight') for x in('gate','up','down')];dn=(D8.float()*pn[:,None]).norm(dim=0)
  HC=hc.view(-1,E);act=[k for k in range(nc) if l in CO[k][1]];s1=torch.zeros(NF);s2=torch.zeros(NF);e2=torch.zeros(NF);n=0;BB=1792
  for i in range(0,len(HC),BB):
    y=rms(HC[i:i+BB].float())*fn;gg=F.silu(lin(y,G8));u=lin(y,U8);s1+=(u*u*gg.abs()).sum(0);s2+=gg.abs().sum(0);e2+=((gg*u)**2).sum(0);n+=len(y)
  sc=(s1/(s2+1e-6)).sqrt()*dn;e2=e2/n*dn**2;od=e2.argsort()  # 働きの小さい順
  st=[]
  for k in act:
    _,_,f,kf,rk=CO[k];cold=torch.zeros(NF,dtype=torch.bool);cold[od[:int(NF*f)]]=True;st.append(dict(k=k,cold=cold,kf=kf,rk=rk,v=[],a1=torch.zeros(NF),a2=torch.zeros(NF)))
  Yb=[];Ob=[]
  for i in range(0,len(HC),BB):   # しきい値
    y=rms(HC[i:i+BB].float())*fn;gg=F.silu(lin(y[::5],G8))*sc
    for t in st:t['v'].append(gg[:,t['cold']].flatten())
  for t in st:v=torch.cat(t['v']);t['thr']=float(v.kthvalue(int(len(v)*(1-t['kf']*NF/int(t['cold'].sum()))))[0]);del t['v'],v
  need=any(t['rk'] for t in st)
  for ps in range(2 if need else 1):
    for i in range(0,len(HC),BB):
      y=rms(HC[i:i+BB].float())*fn;gg=F.silu(lin(y,G8));a=gg*lin(y,U8);s=gg*sc
      if ps==0:
        for t in st:kp=(s>=t['thr'])|~t['cold'];t['a1']+=(a*~kp).sum(0);t['a2']+=(~kp).sum(0)
        o=lin(a,D8);HCn=(HC[i:i+BB].float()+rms(o,1e-8)*pn).to(bf)
        if need:Yb.append(y.to(bf));Ob.append(o.to(bf))
        else:HC[i:i+BB]=HCn
      else:
        for t in st:
          if t['rk']:
            kp=(s>=t['thr'])|~t['cold'];o=Ob[i//BB].float();r=o-lin((a-t['m'])*kp,D8);w=1/((o*pn)**2).mean(1,keepdim=True).sqrt();Z=torch.cat((y@t['P'],torch.ones(len(y),1)),1)*w;t['ZZ']+=Z.T@Z;t['ZR']+=Z.T@(r*w)
        HC[i:i+BB]=(HC[i:i+BB].float()+rms(Ob[i//BB].float(),1e-8)*pn).to(bf)
    if ps==0:
      for t in st:
        t['m']=t['a1']/(t['a2']+3)
        if t['rk']:Y=torch.cat(Yb).float();t['P']=torch.pca_lowrank(Y,q=t['rk'],center=False,niter=2)[2];t['ZZ']=torch.zeros(t['rk']+1,t['rk']+1);t['ZR']=torch.zeros(t['rk']+1,E);del Y
  for t in st:
    if t['rk']:lam=t['ZZ'].diagonal()[:-1].mean()*.01;R=torch.eye(t['rk']+1)*lam;R[-1,-1]=0;t['M']=torch.linalg.solve(t['ZZ']+R,t['ZR'])
    else:t['c']=lin((t['m']*t['cold'])[None],D8)[0]
  del Yb,Ob;T_={t['k']:t for t in st};inf=[]
  for k in range(nc):
    x=hs[k].view(-1,E);m=mask.reshape(-1)
    for i in range(0,len(x),1344):
      y=rms(x[i:i+1344].float())*fn;gg=F.silu(lin(y,G8));a=gg*lin(y,U8);o=lin(a,D8);mm=m[i:i+1344]
      if k in T_ and mm.any():
        t=T_[k];kp=(gg*sc>=t['thr'])|~t['cold'];q=lin(((a-t['m'])*(kp&t['cold'])+a*~t['cold'])[mm],D8)+(((y[mm]@t['P'])@t['M'][:-1]+t['M'][-1]) if t['rk'] else t['c'])
        if i==0:inf.append((k,round(float((kp&t['cold'])[mm].float().mean()),4),round(float((((rms(q)-rms(o[mm]))*pn)**2).sum()/((rms(o[mm])*pn)**2).sum()),3)))
        o[mm]=q
      x[i:i+1344]=(x[i:i+1344].float()+rms(o,1e-8)*pn).to(bf)
  del G8,U8,D8,g,gg,a,o,y;gc.collect()
  if l%3==2 or l==51:torch.save((l+1,hc,hs),'split_st.t');os.replace('split_st.t','split_st.pt')
  say(l,'%.0f秒'%(time.time()-t0),'(条件, 計算した割合, この層の出力のずれ)',inf)
on=W('output_norm.weight');del hc;gc.collect();O=Q.W('output.weight');R=np.zeros((nc,nq,3))
for s in range(nq):
  p=S[s]['p'];tg=torch.tensor(S[s]['ids'][p:]);b=F.log_softmax(torch.load(f'ref_seqq.json_{s}.pt').float(),-1)
  for k in range(nc):q=F.log_softmax(20*torch.tanh(lin(rms(hs[k][s,p-1:Tn-1].float())*on,O)*0.1961161345243454/20),-1);R[k,s]=[float((b.exp()*(b-q)).sum(-1).mean()),float((q.argmax(-1)==b.argmax(-1)).float().mean()),float(-q.gather(1,tg[:,None]).mean())]
for k in range(nc):say('結果 %-36s KLD 日%.4f 英%.4f | 一致 日%.1f 英%.1f'%(CO[k][0],R[k,:6,0].mean(),R[k,6:,0].mean(),100*R[k,:6,1].mean(),100*R[k,6:,1].mean()))
