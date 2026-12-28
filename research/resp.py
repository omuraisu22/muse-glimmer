# 責任分担: どの層のどの重みの「圧縮の誤差」が、最後の答えのずれを作っているか (11〜51層)
#  重み = 元の重み + s×誤差 と考え、s を動かしたときの最後のずれの傾き D を、逆向きの計算1回で全部の重みについて求める。
#  もう1回、答えをくじで選んだときの逆向きの計算をして、重みごとの「自分だけの分」C も求める (ほかの重みとのかけ合わせを除いたもの)
import os,sys,time;os.chdir('/home/claude/sp');sys.path[:0]=['.','/home/claude/why']
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
import gc,json
from lib8 import L8,q8w
from q8mod import run8 as Q
os.environ.update(RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so')
sys.path.insert(0,'/mnt/user-data/outputs/sel');import glimmer_retune as gr
E=6656;BS=3;LA=11;OUT='/home/claude/why/';AT=('attn_q','attn_k','attn_v','attn_gate','attn_output');FF=('ffn_gate','ffn_up','ffn_down');NN=('attn_norm','attn_q_norm','attn_k_norm','post_attention_norm','ffn_norm','post_ffw_norm')
CI=[11,14,17,9,50,21,26,31,36];DOC=[Cal[i] for i in CI]+S;N=len(DOC);ps=torch.tensor([64 if 10<=i<=37 else 32 for i in CI]+[s['p'] for s in S]);TI=[i-3 for i in CI]+list(range(48,57))
JP=torch.tensor([0,0,0,0,0,1,1,1,1]+[1]*6+[0]*3).bool()
lg=open(OUT+'resp.log','a')
def say(*a):print(*a,flush=True);print(*a,file=lg,flush=True)
n_=lambda l,x:f'blk.{l}.{x}.weight'
XF=np.memmap(OUT+'resp_x.dat',np.int16,'r+' if os.path.exists(OUT+'resp_x.dat') else 'w+',shape=(53-LA,N,Tn,E))
get=lambda l,i:torch.from_numpy(np.array(XF[l-LA,i:i+BS])).view(bf).float()
def put(l,h):XF[l-LA]=h.view(torch.int16).numpy()
PF=OUT+'resp_fw.pt'
def heads(x,g,mul):
  Bn=len(x);X=x.reshape(-1,E);q=mul('attn_q',X).view(Bn,Tn,32,128).transpose(1,2);k=mul('attn_k',X).view(Bn,Tn,2,128).transpose(1,2);v=mul('attn_v',X).view(Bn,Tn,2,128).transpose(1,2)
  q=rope(rms(q)*g['attn_q_norm']);k=rope(rms(k)*g['attn_k_norm']);o=F.scaled_dot_product_attention(q,k.repeat_interleave(16,1),v.repeat_interleave(16,1),is_causal=True).transpose(1,2).reshape(-1,4096)
  return rms(mul('attn_output',o*torch.sigmoid(mul('attn_gate',X))),1e-8).view(Bn,Tn,E)
# 1) 20tok/s版を最初から最後まで流し、各層の手前の状態をファイルに残す
if os.path.exists(PF):l0,h=torch.load(PF)
else:l0,h=0,emb(DOC).to(bf)
fl=lambda i:h[i:i+BS].float();mask=torch.arange(Tn)[None]>=ps[:,None];sp=gr.Sparse('/home/claude/sp/ffn4.bin')
for l in range(l0,52):
  t0=time.time();g={x:W(n_(l,x)) for x in NN}
  if l>=LA:put(l,h)
  J=torch.stack([(rms(fl(i))*g['attn_norm']).abs().amax((0,1)) for i in range(0,N,BS)]).amax(0).topk(16)[1];w={x:L8(W(n_(l,x)),None if x=='attn_output' else J,x=='attn_output') for x in AT};mu=lambda x,v:w[x](v)
  for i in range(0,N,BS):h[i:i+BS]=(fl(i)+heads(rms(fl(i))*g['attn_norm'],g,mu)*g['post_attention_norm']).to(bf)
  yy=lambda i:(rms(fl(i))*g['ffn_norm']).view(-1,E);J=torch.stack([yy(i).abs().amax(0) for i in range(0,N,BS)]).amax(0).topk(16)[1];w={x:L8(K2(l,x[4:]) if l<LA else W(n_(l,x)),None if x=='ffn_down' else J,x=='ffn_down') for x in FF};z=None
  if l<LA:z=sp.load(l);z['u']=L8(z['u'],J);z['dT']=L8(z['dT'],None,True)
  for i in range(0,N,BS):
    y=yy(i);m=mask[i:i+BS].reshape(-1);o=torch.empty_like(y);q=~m if z is not None else torch.ones_like(m)
    if q.any():o[q]=w['ffn_down'](F.silu(w['ffn_gate'](y[q]))*w['ffn_up'](y[q]))
    if z is not None and m.any():v=y[m];gg=w['ffn_gate'](v);a=F.silu(gg)*z['u'](v*z['xin']);o[m]=(z['dT']((a-z['mean'])*(gg>=z['gt']))+(v@z['P'].T)@z['M']+z['con'])*z['out']
    h[i:i+BS]=(fl(i)+(rms(o,1e-8)*g['post_ffw_norm']).view(-1,Tn,E)).to(bf)
  del w,z;gc.collect()
  if l%8==7 or l==51:
    if l==51:put(52,h);XF.flush()
    torch.save((l+1,h),PF+'.t');os.replace(PF+'.t',PF)
  say('前向き',l,'%.0f秒'%(time.time()-t0))
del h
# 2) 重みの箱: 前向き・後ろ向き・元のモデルの重み
class Mat:
  def __init__(s,w,w8,J,two):s.f=L8(w,J,two);s.b=L8(w.T.contiguous());s.r=L8(w8,J,two) if w8 is not None else None;s.D=torch.zeros(N);s.C1=torch.zeros(N);s.C2=torch.zeros(N);s.e=s.t=0.
MODE=[0,0]  # 何回目の逆向きか、どの文章からか
class Mul(torch.autograd.Function):
  @staticmethod
  def forward(c,x,m):
    y=m.f(x);c.m=m;c.er=None
    if m.r is not None:c.er=y-m.r(x);m.e+=float((c.er**2).sum());m.t+=float((y**2).sum())
    return y
  @staticmethod
  def backward(c,g):
    if c.er is not None:
      v=(g*c.er).sum(-1).view(-1,Tn);i=MODE[1];k=len(v)
      if MODE[0]==0:c.m.D[i:i+k]+=v.sum(1)
      else:c.m.C1[i:i+k]+=(v**2).sum(1);c.m.C2[i:i+k]+=v.sum(1)**2
    return c.m.b(g),None
SC=0.1961161345243454
def logp(z):return F.log_softmax(20*torch.tanh(z*SC/20),-1)
BF_=OUT+'resp_bw.pt'
if os.path.exists(BF_):l1,G1,G2,R,K,npos=torch.load(BF_,weights_only=False)
else:
  t0=time.time();h8=torch.load('nt_st.pt',mmap=True)[2][TI].clone();on=W('output_norm.weight');keep=np.load('/home/claude/gq/small.npz')['keep'];d,ty,o=Q.T['output.weight'];rb=E//32*34
  OW=torch.empty((len(keep),E),dtype=bf);a=0
  for i in range(0,d[1],16384):
    j=min(d[1],i+16384);k=keep[(keep>=i)&(keep<j)]-i;OW[a:a+len(k)]=deq(Q.rd(Q.B+o+i*rb,(j-i)*rb),(j-i)*E,8,(j-i,E))[k];a+=len(k)
  JO=(rms(h8[:,::7].float())*on).abs().amax((0,1)).topk(24)[1];OM=Mat(OW,None,JO,False);del OW;gc.collect();say('出力の表 %.0f秒'%(time.time()-t0))
  G1=torch.zeros((N,Tn,E));G2=torch.zeros((N,Tn,E));K=np.zeros((N,2));npos=np.zeros(N);torch.manual_seed(0)
  for i in range(N):
    p=int(ps[i])-1;t=logp(OM.f(rms(h8[i,p:Tn-1].float())*on));x=torch.from_numpy(np.array(XF[52-LA,i,p:Tn-1])).view(bf).float()
    with torch.enable_grad():
      x.requires_grad_();q=logp(Mul.apply(rms(x)*on,OM));pt=t.exp();e=(pt*(t-q)).sum(-1);y=torch.multinomial(q.detach().exp(),1);L2=q.gather(1,y).sum()
      G1[i,p:Tn-1]=torch.autograd.grad(e.mean(),x,retain_graph=True)[0];G2[i,p:Tn-1]=torch.autograd.grad(L2,x)[0]
    K[i]=[float(e.mean()),float((q.argmax(-1)==t.argmax(-1)).float().mean())];npos[i]=len(e);del t,q,e,L2
  j=JP.numpy();say('ずれ 日%.4f 英%.4f (評価9本: 日%.4f 英%.4f) 一致 日%.1f 英%.1f'%(K[j,0].mean(),K[~j,0].mean(),K[9:15,0].mean(),K[15:,0].mean(),100*K[j,1].mean(),100*K[~j,1].mean()),'%.0f秒'%(time.time()-t0))
  del OM;gc.collect();l1,R=52,{};torch.save((l1,G1,G2,R,K,npos),BF_)
# 3) 後ろの層から順に、逆向きに計算
for l in range(l1-1,LA-1,-1):
  t0=time.time();g={x:W(n_(l,x)) for x in NN};an,pa,fn,pn=g['attn_norm'],g['post_attention_norm'],g['ffn_norm'],g['post_ffw_norm']
  J=torch.stack([(rms(get(l,i))*an).abs().amax((0,1)) for i in range(0,N,BS)]).amax(0).topk(24)[1]
  m={x:Mat(W(n_(l,x)),q8w(Q,deq,n_(l,x)),None if x=='attn_output' else J,x=='attn_output') for x in AT};mu=lambda x,v:Mul.apply(v,m[x]);mid=torch.empty((N,Tn,E),dtype=bf)
  for i in range(0,N,BS):x=get(l,i);mid[i:i+BS]=(x+heads(rms(x)*an,g,lambda x,v:m[x].f(v))*pa).to(bf)
  J=torch.stack([(rms(mid[i:i+BS].float())*fn).abs().amax((0,1)) for i in range(0,N,BS)]).amax(0).topk(24)[1]
  mf={x:Mat(W(n_(l,x)),q8w(Q,deq,n_(l,x)),None if x=='ffn_down' else J,x=='ffn_down') for x in FF}
  for i in range(0,N,BS):
    MODE[1]=i
    with torch.enable_grad():
      x=mid[i:i+BS].float().requires_grad_();y=(rms(x)*fn).reshape(-1,E);o=Mul.apply(F.silu(Mul.apply(y,mf['ffn_gate']))*Mul.apply(y,mf['ffn_up']),mf['ffn_down']);z=x+(rms(o,1e-8)*pn).view(-1,Tn,E)
      MODE[0]=0;a=torch.autograd.grad(z,x,G1[i:i+BS],retain_graph=True)[0];MODE[0]=1;b=torch.autograd.grad(z,x,G2[i:i+BS])[0];G1[i:i+BS]=a;G2[i:i+BS]=b;del x,y,o,z,a,b
  del mid
  m.update(mf);del mf;gc.collect()
  for i in range(0,N,BS):
    MODE[1]=i
    with torch.enable_grad():
      x=get(l,i).requires_grad_();z=x+heads(rms(x)*an,g,mu)*pa
      MODE[0]=0;a=torch.autograd.grad(z,x,G1[i:i+BS],retain_graph=True)[0];MODE[0]=1;b=torch.autograd.grad(z,x,G2[i:i+BS])[0];G1[i:i+BS]=a;G2[i:i+BS]=b;del x,z,a,b
  for x in m:v=m[x];R[l,x]=dict(D=v.D.numpy().copy(),C1=(v.C1/2).numpy()/npos,C2=(v.C2/2).numpy()/npos,e=v.e/v.t)
  del m,mu;gc.collect();torch.save((l,G1,G2,R,K,npos),BF_+'.t');os.replace(BF_+'.t',BF_)
  k=K[:,0].mean();s=lambda q,xs:100*sum(R[l,x][q].mean() for x in xs)/k
  say('逆向き',l,'%.0f秒'%(time.time()-t0),'傾き÷2 (%%) FFNゲート%.2f up%.2f down%.2f 注意%.2f | 自分だけの分 (%%) %.2f %.2f %.2f %.2f'%(*(s('D',[x])/2 for x in FF),s('D',AT)/2,*(s('C1',[x]) for x in FF),s('C1',AT)))
say('できた')
