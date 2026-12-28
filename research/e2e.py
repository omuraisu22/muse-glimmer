# 倍率の学習: 重みの中身は変えず、行ごとの倍率と正規化の倍率だけを、「最後の答えのずれ」が小さくなるように学習する (最後の数層で試す)
import os,sys,time;os.chdir('/home/claude/sp');sys.path[:0]=['.','/home/claude/why']
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
import gc
from lib8 import L8,q8w
from q8mod import run8 as Q
src=open('/home/claude/why/late4.py').read()
E=6656;BS=3;LA=int(os.environ.get('LA','48'));EP=int(os.environ.get('EP','5'));LR=float(os.environ.get('LR','2e-3'));TAG=os.environ.get('TAG','e2e');AT=('attn_q','attn_k','attn_v','attn_gate','attn_output');NN=('attn_norm','attn_q_norm','attn_k_norm','post_attention_norm','ffn_norm','post_ffw_norm')
i0=src.index('def heads');i1=src.index('for l in range(l0,52)');exec(src[i0:i1])
fl=lambda h,i:h[i:i+BS].float()
lg=open(f'/home/claude/why/{TAG}.log','a')
def say(*a):print(*a,flush=True);print(*a,file=lg,flush=True)
# 1) V110 の状態を LA 層目の手前まで進める
SF=f'/home/claude/why/s{LA}.pt'
if not os.path.exists(SF):
  pv=[k for k in range(42,LA) if os.path.exists(f'/home/claude/why/s{k}.pt')];l1=max(pv) if pv else 41
  h=torch.load(f'/home/claude/why/s{l1}.pt') if pv else torch.cat([torch.load('cl.pt')[1][3:51],torch.load('h41.pt').to(bf)])
  for l in range(l1,LA):
    t0=time.time();n_=lambda x:f'blk.{l}.{x}.weight';g={x:W(n_(x)) for x in NN};an,pa,fn,pn=g['attn_norm'],g['post_attention_norm'],g['ffn_norm'],g['post_ffw_norm']
    J=torch.stack([(rms(fl(h,i))*an).abs().amax((0,1)) for i in range(0,len(h),BS)]).amax(0).topk(16)[1];w={x:L8(W(n_(x)),None if x=='attn_output' else J,x=='attn_output') for x in AT}
    for i in range(0,len(h),BS):x=fl(h,i);h[i:i+BS]=(x+heads(rms(x)*an,g,w)*pa).to(bf)
    yy=lambda i:(rms(fl(h,i))*fn).view(-1,E);J=torch.stack([yy(i).abs().amax(0) for i in range(0,len(h),BS)]).amax(0).topk(16)[1];w={x:L8(W(n_('ffn_'+x)),None if x=='down' else J,x=='down') for x in('gate','up','down')}
    for i in range(0,len(h),BS):y=yy(i);h[i:i+BS]=(fl(h,i)+(rms(w['down'](F.silu(w['gate'](y))*w['up'](y)),1e-8)*pn).view(-1,Tn,E)).to(bf)
    w=None;gc.collect();say('準備',l,'%.0f秒'%(time.time()-t0))
  torch.save(h,SF)
h=torch.load(SF);h8=torch.load('nt_st.pt')[2].clone();gc.collect();assert len(h)==len(h8)==57
ps=torch.tensor([32]*48+[s['p'] for s in S]);on=W('output_norm.weight')
# 2) 重み (前向きと後ろ向き) を用意
class Mat:
  def __init__(s,w,J,two):s.f=L8(w,J,two);s.b=L8(w.T.contiguous())
class Mul(torch.autograd.Function):
  @staticmethod
  def forward(c,x,m):c.m=m;return m.f(x)
  @staticmethod
  def backward(c,g):return c.m.b(g),None
mul=lambda m,x:Mul.apply(x,m)
cn=np.bincount(np.fromfile('/home/claude/train.bin',np.int32),minlength=202048);cn[[int(i) for s in Cal[3:51]+S for i in s['ids']]]+=10**6;VS=np.sort(np.argsort(-cn)[:20000]);d,ty,o=Q.T['output.weight'];rb=E//32*34
OW=torch.empty((len(VS),E),dtype=bf)
for k,i in enumerate(VS):OW[k:k+1]=deq(Q.rd(Q.B+o+int(i)*rb,rb),E,8,(1,E))
JO=(rms(h8[:,::7].float())*on).abs().amax((0,1)).topk(24)[1];OM=Mat(OW,JO,False);del OW,cn;gc.collect()
MW={};G_={}
for l in range(LA,52):
  t0=time.time();n_=lambda x:f'blk.{l}.{x}.weight';G_[l]={x:W(n_(x)) for x in NN};x=fl(h,0);J=torch.stack([(rms(fl(h,i))*G_[l]['attn_norm']).abs().amax((0,1)) for i in range(0,57,9)]).amax(0).topk(24)[1];J2=torch.stack([(rms(fl(h,i))*G_[l]['ffn_norm']).abs().amax((0,1)) for i in range(0,57,9)]).amax(0).topk(24)[1]
  for x in AT:MW[l,x]=Mat(W(n_(x)),None if x=='attn_output' else J,x=='attn_output')
  for x in('gate','up','down'):MW[l,x]=Mat(W(n_('ffn_'+x)),None if x=='down' else J2,x=='down')
  gc.collect();print('重み',l,'%.0f秒'%(time.time()-t0),os.popen('free -m | sed -n 2p').read().split()[2],flush=True)
# 3) 学習する倍率 (はじめは全部1)
P={}
for l in range(LA,52):
  for x in NN:P[l,x]=torch.zeros_like(G_[l][x])
  for x,r in(('attn_q',4096),('attn_k',256),('attn_v',256),('attn_gate',4096),('attn_output',E),('gate',NF),('up',NF),('down',E)):P[l,'s_'+x]=torch.zeros(r)
P['on']=torch.zeros(E)
def layer(l,x):
  g,p=G_[l],P;N=lambda n:g[n]*torch.exp(p[l,n]);s=lambda n:torch.exp(p[l,'s_'+n]);Bn=len(x);X=(rms(x)*N('attn_norm')).reshape(-1,E)
  q=(mul(MW[l,'attn_q'],X)*s('attn_q')).view(Bn,Tn,32,128).transpose(1,2);k=(mul(MW[l,'attn_k'],X)*s('attn_k')).view(Bn,Tn,2,128).transpose(1,2);v=(mul(MW[l,'attn_v'],X)*s('attn_v')).view(Bn,Tn,2,128).transpose(1,2)
  q=rope(rms(q)*N('attn_q_norm'));k=rope(rms(k)*N('attn_k_norm'));o=F.scaled_dot_product_attention(q,k.repeat_interleave(16,1),v.repeat_interleave(16,1),is_causal=True).transpose(1,2).reshape(-1,4096)
  o=mul(MW[l,'attn_output'],o*torch.sigmoid(mul(MW[l,'attn_gate'],X)*s('attn_gate')))*s('attn_output');x=x+(rms(o,1e-8)*N('post_attention_norm')).view(Bn,Tn,E)
  y=(rms(x)*N('ffn_norm')).reshape(-1,E);a=F.silu(mul(MW[l,'gate'],y)*s('gate'))*(mul(MW[l,'up'],y)*s('up'));o=mul(MW[l,'down'],a)*s('down');return x+(rms(o,1e-8)*N('post_ffw_norm')).view(Bn,Tn,E)
SC=0.1961161345243454
def logp(z):return F.log_softmax(20*torch.tanh(z*SC/20),-1)
def loss(i,idx):  # idx の文章の、答えのずれ
  x=h[idx].float()
  for l in range(LA,52):x=layer(l,x)
  m=torch.arange(Tn)[None]>=ps[idx][:,None]-1;m[:,-1]=False
  with torch.no_grad():t=logp(OM.f((rms(h8[idx].float())*on)[m]));pt=t.exp()
  q=logp(mul(OM,(rms(x)*(on*torch.exp(P['on'])))[m]));return (pt*(t-q)).sum(-1),(q.argmax(-1)==t.argmax(-1)),m
def score(ids):
  a=[];b=[]
  for k in range(0,len(ids),BS):
    z=ids[k:k+BS];e,c,m=loss(0,z)
    n=m.sum(1).tolist();a+=[float(v.mean()) for v in e.split(n)];b+=[float(v.float().mean()) for v in c.split(n)]
  return np.array(a),np.array(b)
TR=list(range(0,42));CH=list(range(42,48));TE=list(range(48,57))
def rep(tag):
  t0=time.time();a,b=score(CH+TE);say(tag,'選ぶ用 %.4f | 評価 日%.4f 英%.4f 一致 日%.1f 英%.1f  (%.0f秒)'%(a[:6].mean(),a[6:12].mean(),a[12:].mean(),100*b[6:12].mean(),100*b[12:].mean(),time.time()-t0));return a[:6].mean()
rep('学習前');keys=list(P);MM={k:torch.zeros_like(P[k]) for k in keys};VV={k:torch.zeros_like(P[k]) for k in keys};st=0;tot=EP*len(TR)//BS;rng=np.random.default_rng(0);best=(9,None)
for ep in range(EP):
  t0=time.time();pm=rng.permutation(TR);ls=[]
  for k in range(0,len(TR),BS):
    with torch.enable_grad():
      for z in keys:P[z]=P[z].detach().requires_grad_()
      gr=None;tl=0.
      for one in pm[k:k+BS].tolist():
        e,_,_=loss(0,[one]);L=e.mean()/BS;g1=torch.autograd.grad(L,[P[z] for z in keys]);gr=g1 if gr is None else [a.add_(b) for a,b in zip(gr,g1)];tl+=float(L);del e,L,g1
    ls.append(tl);st+=1;lr=LR*min(1,st/5)*(.5+.5*np.cos(np.pi*st/(tot+1)))
    for z,g in zip(keys,gr):
      MM[z].mul_(.9).add_(g,alpha=.1);VV[z].mul_(.99).addcmul_(g,g,value=.01);P[z]=P[z].detach()-lr*(MM[z]/(1-.9**st))/((VV[z]/(1-.99**st)).sqrt()+1e-10)
  c=rep('%d周目 学習中のずれ %.4f %.0f秒'%(ep+1,np.mean(ls),time.time()-t0))
  if c<best[0]:best=(c,{z:P[z].clone() for z in keys})
  torch.save((ep,best,P),f'/home/claude/why/{TAG}.pt')
