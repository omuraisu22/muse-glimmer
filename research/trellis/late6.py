# 41〜51層の IQ2_XXS の重みを、同じ容量の自作の形式 (トレリス) に置きかえて、最後の答えのずれを見る
import os,sys,time;os.chdir('/home/claude/sp');sys.path[:0]=['.','/home/claude/why','/home/claude/tcq']
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
import gc
from lib8 import L8,q8w
from q8mod import run8 as Q
import tq;sys.path.insert(0,'/home/claude/tcq2');import tq3
E=6656;BS=3;GM=float(os.environ.get('GM','.35'));ST=f'/home/claude/tcq/late5_{GM}.pt';TB=np.load('/home/claude/tcq/T4.npy');AT=('attn_q','attn_k','attn_v','attn_gate','attn_output');FF=('ffn_gate','ffn_up','ffn_down');NN=('attn_norm','attn_q_norm','attn_k_norm','post_attention_norm','ffn_norm','post_ffw_norm')
if os.path.exists(ST):l0,hc,hn=torch.load(ST)
else:l0=41;hc=torch.load('cl.pt',mmap=True)[1][:48].clone();hn=torch.load('h41.pt').to(bf)
lg=open('/home/claude/tcq/late5.log','a')
def say(*a):print(*a,flush=True);print(*a,file=lg,flush=True)
fl=lambda h,i:h[i:i+BS].float();say('H^',GM)
def heads(x,g,w):
  Bn=len(x);X=x.reshape(-1,E);q=w['attn_q'](X).view(Bn,Tn,32,128).transpose(1,2);k=w['attn_k'](X).view(Bn,Tn,2,128).transpose(1,2);v=w['attn_v'](X).view(Bn,Tn,2,128).transpose(1,2)
  q=rope(rms(q)*g['attn_q_norm']);k=rope(rms(k)*g['attn_k_norm']);o=F.scaled_dot_product_attention(q,k.repeat_interleave(16,1),v.repeat_interleave(16,1),is_causal=True).transpose(1,2).reshape(-1,4096)
  return rms(w['attn_output'](o*torch.sigmoid(w['attn_gate'](X))),1e-8).view(Bn,Tn,E)
isx=lambda x:TY[T[f'blk.{l}.{x}.weight'][1]][0]=='iq2_xxs'
def gram(f,cut=4):  # 入力どうしの関係
  H=None;n=0
  for i in range(0,len(hc),BS):
    y=f(i).view(-1,Tn,f.C)[:,cut:].reshape(-1,f.C)
    if H is None:H=torch.zeros(f.C,f.C)
    H.addmm_(y.T,y);n+=len(y)
  return H.div_(n)
for l in range(l0,52):
  t0=time.time();n_=lambda x:f'blk.{l}.{x}.weight';g={x:W(n_(x)) for x in NN};an,pa,fn,pn=g['attn_norm'],g['post_attention_norm'],g['ffn_norm'],g['post_ffw_norm'];inf=[]
  def redo(xs,f,J,w):  # xs の重みを圧縮し直す
    xs=[x for x in xs if isx(x)]
    if not xs:return
    H=gram(f);fc=tq.power(H,GM);del H;te=torch.cat([f.t(i) for i in range(0,len(hn),BS)])[::3]
    for x in xs:
      w8=q8w(Q,deq,n_(x)).float();r=te@w8.T;s=float((r**2).sum());e0=float(((te@W(n_(x)).float().T-r)**2).sum())/s;q=tq3.quant(w8,fc,2);inf.append((x,round(e0,4),round(float(((te@q.T-r)**2).sum())/s,4)));w[x]=L8(q,J);del w8,q,r
  def F_(c,t,C):c.t=t;c.C=C;return c
  J=torch.stack([(rms(fl(h,i))*an).abs().amax((0,1)) for h in(hc,hn) for i in range(0,len(h),BS)]).amax(0).topk(16)[1];w={x:L8(W(n_(x)),None if x=='attn_output' else J,x=='attn_output') for x in AT}
  redo(('attn_q','attn_k','attn_v','attn_gate'),F_(lambda i:(rms(fl(hc,i))*an).view(-1,E),lambda i:(rms(fl(hn,i))*an).view(-1,E),E),J,w)
  for h in(hc,hn):
    for i in range(0,len(h),BS):x=fl(h,i);h[i:i+BS]=(x+heads(rms(x)*an,g,w)*pa).to(bf)
  del w;yy=lambda h,i:(rms(fl(h,i))*fn).view(-1,E);J=torch.stack([yy(h,i).abs().amax(0) for h in(hc,hn) for i in range(0,len(h),BS)]).amax(0).topk(16)[1];w={x:L8(W(n_(x)),None if x=='ffn_down' else J,x=='ffn_down') for x in FF}
  redo(('ffn_gate','ffn_up'),F_(lambda i:yy(hc,i),lambda i:yy(hn,i),E),J,w)
  mid=lambda h,i:F.silu(w['ffn_gate'](yy(h,i)))*w['ffn_up'](yy(h,i))
  if isx('ffn_down'):
    H=torch.zeros(NF,NF);n=0
    for i in range(0,len(hc),BS):y=mid(hc,i).view(-1,Tn,NF)[:,4:].reshape(-1,NF).flip(1).contiguous();H.addmm_(y.T,y);n+=len(y)
    H/=n;d=H.diagonal().clone();H*=.9;H.diagonal().copy_(d+.2*d.mean());fc=tq.Fac(H);del H,y;gc.collect();te=torch.cat([mid(hn,i) for i in range(0,len(hn),BS)])[::3];x='ffn_down'
    w8=q8w(Q,deq,n_(x)).float();r=te@w8.T;s=float((r**2).sum());e0=float(((te@W(n_(x)).float().T-r)**2).sum())/s;q=tq3.quant(w8,fc,2);inf.append((x,round(e0,4),round(float(((te@q.T-r)**2).sum())/s,4)));w[x]=L8(q,None,True);del w8,q,r,fc,te
  for h in(hc,hn):
    for i in range(0,len(h),BS):h[i:i+BS]=(fl(h,i)+(rms(w['ffn_down'](mid(h,i)),1e-8)*pn).view(-1,Tn,E)).to(bf)
  del w;gc.collect();torch.save((l+1,hc,hn),ST+'.t');os.replace(ST+'.t',ST);say(l,'%.0f秒'%(time.time()-t0),'圧縮の誤差 (前, 後)',inf)
