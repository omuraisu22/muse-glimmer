# 「取り戻す分」を外し、圧縮の誤差だけを減らす選び直し (本物の IQ2_XXS、容量も形式も同じ) を 41〜49層のゲートと up で行い、最後の答えのずれを見る
import os,sys,time;os.chdir('/home/claude/sp');sys.path[:0]=['.','/home/claude/why']
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
import gc
from lib8 import L8,q8w
from q8mod import run8 as Q
E=6656;BS=3;NEW='/home/claude/gq/new/';ST='/home/claude/why/late4.pt';AT=('attn_q','attn_k','attn_v','attn_gate','attn_output');NN=('attn_norm','attn_q_norm','attn_k_norm','post_attention_norm','ffn_norm','post_ffw_norm')
G=ctypes.CDLL('/home/claude/gq/gq.so');P_=lambda t:ctypes.c_void_p(t.data_ptr() if hasattr(t,'data_ptr') else t.ctypes.data)
def al(*s):
  n=int(np.prod(s));b=np.empty(n+16,np.float32);o=(-b.ctypes.data%64)//4;return b[o:o+n].reshape(s)
def raw(nm):d,t,o=T[nm];n=int(np.prod(d));return np.frombuffer(rd(B+o,n//TY[t][1]*TY[t][2]),np.uint8).copy()
def dqn(nm,q):d,t,o=T[nm];return deq(bytearray(q.tobytes()),int(np.prod(d)),t,(d[1],d[0]))
def pack(H):
  Hp=al(E*E);Hd=al(E*256);H=H.contiguous();G.pack(P_(H),ctypes.c_int64(E),P_(Hp),P_(Hd));return Hp,Hd
def tune(Wf,HP,q,R,sw):
  st=(ctypes.c_double*64)();G.tune(P_(Wf),P_(HP[0]),P_(HP[1]),P_(q),ctypes.c_int64(R),ctypes.c_int64(E),sw,2,st);return [st[i] for i in range(sw+1)]
if os.path.exists(ST):l0,hc,hn,hb=torch.load(ST)
else:l0=41;c=torch.load('cl.pt');hc=c[1];hn=torch.load('h41.pt').to(bf);hb=hn.clone();print(hc.shape,hn.shape)
lg=open('/home/claude/why/late4.log','a')
def say(*a):print(*a,flush=True);print(*a,file=lg,flush=True)
fl=lambda h,i:h[i:i+BS].float()
def heads(x,g,w):
  Bn=len(x);X=x.reshape(-1,E);q=w['attn_q'](X).view(Bn,Tn,32,128).transpose(1,2);k=w['attn_k'](X).view(Bn,Tn,2,128).transpose(1,2);v=w['attn_v'](X).view(Bn,Tn,2,128).transpose(1,2)
  q=rope(rms(q)*g['attn_q_norm']);k=rope(rms(k)*g['attn_k_norm']);o=F.scaled_dot_product_attention(q,k.repeat_interleave(16,1),v.repeat_interleave(16,1),is_causal=True).transpose(1,2).reshape(-1,4096)
  return rms(w['attn_output'](o*torch.sigmoid(w['attn_gate'](X))),1e-8).view(Bn,Tn,E)
for l in range(l0,52):
  t0=time.time();n_=lambda x:f'blk.{l}.{x}.weight';g={x:W(n_(x)) for x in NN};an,pa,fn,pn=g['attn_norm'],g['post_attention_norm'],g['ffn_norm'],g['post_ffw_norm']
  J=torch.stack([(rms(fl(h,i))*an).abs().amax((0,1)) for h in(hc,hn,hb) for i in range(0,len(h),BS)]).amax(0).topk(16)[1]
  w={x:L8(W(n_(x)),None if x=='attn_output' else J,x=='attn_output') for x in AT}
  for h in(hc,hn,hb):
    for i in range(0,len(h),BS):x=fl(h,i);h[i:i+BS]=(x+heads(rms(x)*an,g,w)*pa).to(bf)
  del w;yy=lambda h,i:(rms(fl(h,i))*fn).view(-1,E);J=torch.stack([yy(h,i).abs().amax(0) for h in(hc,hn,hb) for i in range(0,len(h),BS)]).amax(0).topk(16)[1]
  wb={x:W(n_('ffn_'+x)) for x in('gate','up','down')};old={x:L8(wb[x],None if x=='down' else J,x=='down') for x in wb};new=dict(old);inf=[]
  todo=[x for x in('gate','up') if TY[T[n_('ffn_'+x)][1]][0]=='iq2_xxs']
  if todo:
    HP=None
    if any(not os.path.exists(NEW+n_('ffn_'+x)) for x in todo):
      H=torch.zeros(E,E);n=0
      for i in range(0,len(hc),BS):y=yy(hc,i).view(-1,Tn,E)[:,4:].reshape(-1,E);H.addmm_(y.T,y);n+=len(y)
      H/=n;dg=H.diagonal().clone();H*=.95;H[range(E),range(E)]=dg+.05*dg.mean();HP=pack(H);del H
    te=torch.cat([yy(hn,i) for i in range(0,len(hn),BS)])[::3]
    for x in todo:
      nm=n_('ffn_'+x);w8=q8w(Q,deq,nm)
      if os.path.exists(NEW+nm):q=np.fromfile(NEW+nm,np.uint8)
      else:
        q=raw(nm);wf=al(NF,E);torch.from_numpy(wf)[:]=w8.float();st=tune(wf,HP,q,NF,4);del wf;q.tofile(NEW+nm+'.t');os.replace(NEW+nm+'.t',NEW+nm)
      r=L8(w8,J,True)(te);b=L8(dqn(nm,q),J,True)
      e=lambda f:float(((f(te)-r)**2).sum()/(r**2).sum());inf.append((x,round(e(L8(wb[x],J,True)),4),round(e(b),4)));new[x]=L8(dqn(nm,q),J);del w8,r,b
    del HP
  del wb
  for h,ww in((hc,new),(hn,new),(hb,old)):
    for i in range(0,len(h),BS):y=yy(h,i);h[i:i+BS]=(fl(h,i)+(rms(ww['down'](F.silu(ww['gate'](y))*ww['up'](y)),1e-8)*pn).view(-1,Tn,E)).to(bf)
  del old,new;gc.collect();torch.save((l+1,hc,hn,hb),ST+'.t');os.replace(ST+'.t',ST);say(l,'%.0f秒'%(time.time()-t0),'圧縮の誤差 (前, 後)',inf)
