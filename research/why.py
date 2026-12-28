# V120 はなぜ「重み1つずつは良いのに、つなげると悪い」のか。目標の式の「前の層のずれを取り戻す」部分だけを取り出して、52層を実際につなげて比べる
#  基準 = 20tok/s版 / 取り戻す = 基準の重み + 0.85×(取り戻す分)。圧縮の誤差はそのまま / 誤差だけ減 = 取り戻す分なしで、圧縮の誤差のエネルギーを25%減らしたもの
import os,sys,time;os.chdir('/home/claude/sp');sys.path[:0]=['.','/home/claude/why']
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
import gc,re,threading,pickle
from lib8 import L8,q8w,mk
from q8mod import run8 as Q
os.environ.update(RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so')
sys.path.insert(0,'/mnt/user-data/outputs/sel');import glimmer_retune as gr
E=6656;BS=3;NC=int(os.environ.get('NC','18'));KAP=.85;SQ=.75**.5;K=384;OUT='/home/claude/why/';ST=OUT+'st.pt'
Q8=lambda n:q8w(Q,deq,n)
MOD={l:set() for l in range(52)}
for m in re.finditer(r'blk\.(\d+)\.(\w+)\.weight\s+ずれ [\d.]+ → [\d.]+',open('/home/claude/muse-glimmer/results/retune-log.txt').read()):MOD[int(m[1])].add(m[2])
CA=Cal[4:4+NC*3:3];DOC=CA+S;nT=len(S);ps=torch.tensor([s['p'] if i%2 else 32 for i,s in enumerate(CA)]+[s['p'] for s in S]);mask=torch.arange(Tn)[None]>=ps[:,None]
sp=gr.Sparse('/home/claude/sp/ffn4.bin');AT=('attn_q','attn_k','attn_v','attn_gate','attn_output');NN=('attn_norm','attn_q_norm','attn_k_norm','post_attention_norm','ffn_norm','post_ffw_norm')
lg=open(OUT+'why.log','a')
def say(*a):print(*a,flush=True);print(*a,file=lg,flush=True)
if os.path.exists(ST):l0,h8,hd,hc,he,REC=torch.load(ST,weights_only=False)
else:l0=0;h8=emb(DOC).to(bf);hd=h8.clone();hc=h8[NC:].clone();he=hc.clone();REC=[]
fl=lambda h,i:h[i:i+BS].float()
def heads(x,g,w):
  Bn=len(x);X=x.reshape(-1,E);q=w['attn_q'](X).view(Bn,Tn,32,128).transpose(1,2);k=w['attn_k'](X).view(Bn,Tn,2,128).transpose(1,2);v=w['attn_v'](X).view(Bn,Tn,2,128).transpose(1,2)
  q=rope(rms(q)*g['attn_q_norm']);k=rope(rms(k)*g['attn_k_norm'])
  o=F.scaled_dot_product_attention(q,k.repeat_interleave(16,1),v.repeat_interleave(16,1),is_causal=True).transpose(1,2).reshape(-1,4096)
  return rms(w['attn_output'](o*torch.sigmoid(w['attn_gate'](X))),1e-8).view(Bn,Tn,E)
def fit(Y,T_):  # きれいな入力を、ずれた入力から当てる直線の式 (V120と同じ考え方)
  D=T_-Y;Qp=torch.pca_lowrank(Y,q=K,center=False,niter=2)[2];Z=Y@Qp;ZZ=Z.T@Z;ZZ+=torch.eye(K)*ZZ.diagonal().mean()*.01;B1=torch.linalg.solve(ZZ,Z.T@D);R=Y-Z@Qp.T;D-=Z@B1;b=(R*D).sum(0)/((R*R).sum(0)*1.02+1e-9);return Qp,B1,b
def comp(A,y):Qp,B1,b=A;z=y@Qp;return z@B1+b*(y-z@Qp.T)
def modw(q,w8,A):
  Qp,B1,b=A;V=(B1.T-b[:,None]*Qp)
  def f(i,j):t=w8[i:j].float();return q[i:j].float()+KAP*((t@V)@Qp.T+t*b)
  return f
def redw(q,w8):return lambda i,j:w8[i:j].float()+SQ*(q[i:j].float()-w8[i:j].float())
class M_:  # 誤差をためて、ふつうの誤差・大きさの違いを除いた誤差・大きさの比を出す
  def __init__(s):s.a=s.b=s.c=0.
  def add(s,o,t):o=o.reshape(-1).double();t=t.reshape(-1).double();s.a+=float(o@o);s.b+=float(o@t);s.c+=float(t@t)
  def r(s):return [round((s.a-2*s.b+s.c)/s.c,4),round(1-s.b**2/(s.a*s.c),4),round(s.b/s.c,3)]
class A_:  # ずれの収支: いまのずれ e、この計算で新しく足されるずれ d、その向きの関係 2<e,d>
  def __init__(s):s.v=[0.,0.,0.]
  def add(s,e,d):e=e.reshape(-1).double();d=d.reshape(-1).double();s.v[0]+=float(e@e);s.v[1]+=float(d@d);s.v[2]+=2*float(e@d)
  def r(s,H):return [round(x/H,5) for x in s.v]
pre={}
def ahead(l):  # 次の層のファイルを先に読んでおく
  if l<52:
    for x in AT+('ffn_gate','ffn_up','ffn_down'):
      d,t,o=Q.T[f'blk.{l}.{x}.weight'];os.posix_fadvise(Q.fd,Q.B+o,int(np.prod(d))//32*34,os.POSIX_FADV_WILLNEED)
for l in range(l0,52):
  t0=time.time();n_=lambda x:f'blk.{l}.{x}.weight';g={x:W(n_(x)) for x in NN};rec=dict(l=l,mod=sorted(MOD[l]));mo=MOD[l]
  # 注意
  an,pa=g['attn_norm'],g['post_attention_norm'];y8=lambda i:rms(fl(h8,i))*an;yd=lambda i:rms(fl(hd,i))*an
  J=torch.stack([y8(i).abs().amax((0,1)) for i in range(0,len(h8),BS)]+[yd(i).abs().amax((0,1)) for i in range(0,len(hd),BS)]).amax(0).topk(16)[1];ma=mo&{'attn_q','attn_k','attn_v','attn_gate'};A=None
  if ma:A=fit(torch.cat([yd(i)[:,4:].reshape(-1,E) for i in range(0,NC,BS)]),torch.cat([y8(i)[:,4:].reshape(-1,E) for i in range(0,NC,BS)]))
  w8,wc,wd,we={}, {}, {}, {}
  for x in AT:
    a=Q8(n_(x));b=W(n_(x));j=None if x=='attn_output' else J;tw=x=='attn_output';w8[x]=L8(a,j,tw);wc[x]=wd[x]=we[x]=L8(b,j,tw)
    if x in ma:wd[x]=mk(*b.shape,modw(b,a,A),j,tw)
    if x in mo:we[x]=mk(*b.shape,redw(b,a),j,tw)
  del a,b
  m0,m1,mc,me=M_(),M_(),M_(),M_();AC={k:A_() for k in('C','D','E','D前')};H2=float((h8[NC:].float()**2).sum())
  for i in range(0,len(h8),BS):
    o8=heads(y8(i),g,w8);od=heads(yd(i),g,wd)
    if i>=NC:
      k=i-NC;m1.add(od,o8);oc=heads(rms(fl(hc,k))*an,g,wc);oe=heads(rms(fl(he,k))*an,g,we);mc.add(oc,o8);me.add(oe,o8)
      e=fl(hd,i)-fl(h8,i);AC['D'].add(e,(od-o8)*pa);AC['C'].add(fl(hc,k)-fl(h8,i),(oc-o8)*pa);AC['E'].add(fl(he,k)-fl(h8,i),(oe-o8)*pa)
      if ma:o0=heads(yd(i),g,wc);m0.add(o0,o8);AC['D前'].add(e,(o0-o8)*pa)
      hc[k:k+BS]=(fl(hc,k)+oc*pa).to(bf);he[k:k+BS]=(fl(he,k)+oe*pa).to(bf)
    h8[i:i+BS]=(fl(h8,i)+o8*pa).to(bf);hd[i:i+BS]=(fl(hd,i)+od*pa).to(bf)
  rec['att']=dict(C=mc.r(),D=m1.r(),E=me.r(),**({'D前':m0.r()} if ma else {}));rec['収支 注意']={k:v.r(H2) for k,v in AC.items() if v.v[1]};del w8,wc,wd,we
  # FFN
  fn,pn=g['ffn_norm'],g['post_ffw_norm'];y8=lambda i:(rms(fl(h8,i))*fn).view(-1,E);yd=lambda i:(rms(fl(hd,i))*fn).view(-1,E)
  J=torch.stack([y8(i).abs().amax(0) for i in range(0,len(h8),BS)]+[yd(i).abs().amax(0) for i in range(0,len(hd),BS)]).amax(0).topk(16)[1];mf=mo&{'ffn_gate','ffn_up'};A=None
  if mf:
    cut=lambda y:y.view(-1,Tn,E)[:,4:].reshape(-1,E);A=fit(torch.cat([cut(yd(i)) for i in range(0,NC,BS)]),torch.cat([cut(y8(i)) for i in range(0,NC,BS)]))
    a=b=0.
    for i in range(NC,len(h8),BS):u,v=cut(y8(i)),cut(yd(i));a+=float(((u-v-KAP*comp(A,v))**2).sum());b+=float(((u-v)**2).sum())
    rec['入力のずれが減る割合']=round(1-a/b,3)
  w8,wc,wd,we={}, {}, {}, {}
  for x in('gate','up','down'):
    a=Q8(n_('ffn_'+x));b=K2(l,x) if l<12 else W(n_('ffn_'+x));j=None if x=='down' else J;tw=x=='down';w8[x]=L8(a,j,tw);wc[x]=wd[x]=we[x]=L8(b,j,tw)
    if 'ffn_'+x in mf:wd[x]=mk(*b.shape,modw(b,a,A),j,tw)
    if 'ffn_'+x in mo and x!='down':we[x]=mk(*b.shape,redw(b,a),j,tw)
  del a,b;z=None
  if l<11:z=sp.load(l);z['u']=L8(z['u'],J);z['dT']=L8(z['dT'],None,True)
  def ffo(y,w,m):  # 正規化する前の FFN の出力
    if z is None:return w['down'](F.silu(w['gate'](y))*w['up'](y))
    o=torch.empty_like(y);q=~m
    if q.any():o[q]=w['down'](F.silu(w['gate'](y[q]))*w['up'](y[q]))
    if m.any():v=y[m];gg=w['gate'](v);a=F.silu(gg)*z['u'](v*z['xin']);o[m]=(z['dT']((a-z['mean'])*(gg>=z['gt']))+(v@z['P'].T)@z['M']+z['con'])*z['out']
    return o
  MM={k:M_() for k in('gate前','gate後','up前','up後','正規化の前 前','正規化の前 後','正規化の後 前','正規化の後 後','C','E')};AC={k:A_() for k in('C','D','E','D前')};H2=float((h8[NC:].float()**2).sum())
  for i in range(0,len(h8),BS):
    v8,vd=y8(i),yd(i);m=mask[i:i+BS].reshape(-1);r8=w8['down'](F.silu(w8['gate'](v8))*w8['up'](v8));o8=rms(r8,1e-8);rd_=ffo(vd,wd,m);od=rms(rd_,1e-8)
    if i>=NC:
      k=i-NC;x8=fl(h8,i).view(-1,E);e=fl(hd,i).view(-1,E)-x8;AC['D'].add(e,(od-o8)*pn)
      if mf:
        for x in('gate','up'):t=w8[x](v8);MM[x+'前'].add(wc[x](vd),t);MM[x+'後'].add(wd[x](vd),t)
        r0=ffo(vd,wc,m);MM['正規化の前 前'].add(r0,r8);MM['正規化の後 前'].add(rms(r0,1e-8)*pn,o8*pn);AC['D前'].add(e,(rms(r0,1e-8)-o8)*pn);MM['正規化の前 後'].add(rd_,r8)
      MM['正規化の後 後'].add(od*pn,o8*pn)
      for nm,h,w in(('C',hc,wc),('E',he,we)):o=rms(ffo((rms(fl(h,k))*fn).view(-1,E),w,m),1e-8);MM[nm].add(o*pn,o8*pn);AC[nm].add(fl(h,k).view(-1,E)-x8,(o-o8)*pn);h[k:k+BS]=(fl(h,k)+(o*pn).view(-1,Tn,E)).to(bf)
    h8[i:i+BS]=(fl(h8,i)+(o8*pn).view(-1,Tn,E)).to(bf);hd[i:i+BS]=(fl(hd,i)+(od*pn).view(-1,Tn,E)).to(bf)
  rec['収支 FFN']={k:v.r(H2) for k,v in AC.items() if v.v[1]};rec['ffn']={k:v.r() for k,v in MM.items() if v.c};del w8,wc,wd,we,z;gc.collect()
  T8=h8[NC:].float();s=float((T8**2).sum());dr={}
  for nm,h in(('C',hc),('D',hd[NC:]),('E',he)):
    e=h.float()-T8;ms=mask[NC:];q=e[ms];dr[nm]=[round(float((e**2).sum())/s,4),round(float((h.float()*T8).sum())/s,3),round(float((q.mean(0)**2).sum()*len(q)/(q**2).sum()),3)]
  rec['ずれ・大きさ・共通分']=dr;REC.append(rec);say(l,'%.0f秒'%(time.time()-t0),rec);threading.Thread(target=ahead,args=(l+1,)).start()
  if l%4==3 or l==51:torch.save((l+1,h8,hd,hc,he,REC),OUT+'st.t');os.replace(OUT+'st.t',ST)
  if os.environ.get('STOP') and l>=int(os.environ['STOP']):sys.exit()
