# 41〜49層のゲートと up で、圧縮の誤差のうち「大きな成分 (1〜512番)」だけ消した場合と「細かい成分 (513番〜)」だけ消した場合で、最後の答えがどれだけ良くなるか
import os,sys,time;os.chdir('/home/claude/sp');sys.path[:0]=['.','/home/claude/why']
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
import gc
from lib8 import L8,q8w,mk
from q8mod import run8 as Q
src=open('/home/claude/why/late4.py').read()
E=6656;BS=3;KT=512;ST='/home/claude/why/who.pt';AT=('attn_q','attn_k','attn_v','attn_gate','attn_output');NN=('attn_norm','attn_q_norm','attn_k_norm','post_attention_norm','ffn_norm','post_ffw_norm')
i0=src.index('def heads');i1=src.index('for l in range(l0,52)');exec(src[i0:i1])
fl=lambda h,i:h[i:i+BS].float()
if os.path.exists(ST):l0,hc,hv=torch.load(ST)
else:l0=41;hc=torch.load('cl.pt')[1][::2].clone();h=torch.load('h41.pt').to(bf);hv=[h.clone() for _ in range(3)]
lg=open('/home/claude/why/who.log','a')
def say(*a):print(*a,flush=True);print(*a,file=lg,flush=True)
for l in range(l0,52):
  t0=time.time();n_=lambda x:f'blk.{l}.{x}.weight';g={x:W(n_(x)) for x in NN};an,pa,fn,pn=g['attn_norm'],g['post_attention_norm'],g['ffn_norm'],g['post_ffw_norm'];al_=[hc]+hv
  J=torch.stack([(rms(fl(h,i))*an).abs().amax((0,1)) for h in al_ for i in range(0,len(h),BS)]).amax(0).topk(16)[1]
  w={x:L8(W(n_(x)),None if x=='attn_output' else J,x=='attn_output') for x in AT}
  for h in al_:
    for i in range(0,len(h),BS):x=fl(h,i);h[i:i+BS]=(x+heads(rms(x)*an,g,w)*pa).to(bf)
  del w;yy=lambda h,i:(rms(fl(h,i))*fn).view(-1,E);J=torch.stack([yy(h,i).abs().amax(0) for h in al_ for i in range(0,len(h),BS)]).amax(0).topk(16)[1]
  wb={x:W(n_('ffn_'+x)) for x in('gate','up','down')};old={x:L8(wb[x],None if x=='down' else J,x=='down') for x in wb};nw=[dict(old) for _ in range(3)];inf=[]
  todo=[x for x in('gate','up') if TY[T[n_('ffn_'+x)][1]][0]=='iq2_xxs']
  if todo:
    H=torch.zeros(E,E);n=0
    for i in range(0,len(hc),BS):y=yy(hc,i).view(-1,Tn,E)[:,4:].reshape(-1,E);H.addmm_(y.T,y);n+=len(y)
    ev,V=torch.linalg.eigh(H/n);V=V[:,-KT:].contiguous();rest=float(ev[:-KT].sum()/ev.sum());del H
    for x in todo:
      w8=q8w(Q,deq,n_('ffn_'+x));b=wb[x]
      def top(i,j):d=b[i:j].float()-w8[i:j].float();return (d@V)@V.T,d
      nw[0][x]=mk(NF,E,lambda i,j:(lambda t:w8[i:j].float()+t[1]-t[0])(top(i,j)),J)   # 大きな成分の誤差を消す
      nw[1][x]=mk(NF,E,lambda i,j:(lambda t:w8[i:j].float()+t[0])(top(i,j)),J)          # 細かい成分の誤差を消す
      nw[2][x]=L8(w8,J)                                                                  # 全部消す
      y=yy(hv[2],0)[::3];r=L8(w8,J,True)(y);inf.append((x,[round(float(((f(y)-r)**2).sum()/(r**2).sum()),4) for f in(old[x],nw[0][x],nw[1][x])]));del w8
    del V
  del wb
  for h,ww in zip(al_,[old]+nw):
    for i in range(0,len(h),BS):y=yy(h,i);h[i:i+BS]=(fl(h,i)+(rms(ww['down'](F.silu(ww['gate'](y))*ww['up'](y)),1e-8)*pn).view(-1,Tn,E)).to(bf)
  del old,nw;gc.collect();torch.save((l+1,hc,hv),ST+'.t');os.replace(ST+'.t',ST);say(l,'%.0f秒'%(time.time()-t0),'誤差 [元, 大きな成分を消す, 細かい成分を消す]',inf)
del hc;gc.collect();on=W('output_norm.weight');N=lambda h:rms(h.float())*on;cond=dict(zip(('大きな成分(1-512)の誤差を消す','細かい成分(513-)の誤差を消す','全部消す'),map(N,hv)))
J=cond['全部消す'].abs().amax((0,1)).topk(16)[1];d,ty,o=Q.T['output.weight'];rb=E//32*34;OO=[]
for i in range(0,d[1],16384):j=min(d[1],i+16384);OO.append(L8(deq(Q.rd(Q.B+o+i*rb,(j-i)*rb),(j-i)*E,8,(j-i,E)),J,True))
R={k:np.zeros((nq,2)) for k in cond}
for s in range(nq):
  p=S[s]['p'];r=F.log_softmax(torch.load(f'ref_seqq.json_{s}.pt').float(),-1);pr=r.exp()
  for k,h in cond.items():q=F.log_softmax(20*torch.tanh(torch.cat([f(h[s,p-1:Tn-1]) for f in OO],1)*0.1961161345243454/20),-1);R[k][s]=[float((pr*(r-q)).sum(-1).mean()),float((q.argmax(-1)==r.argmax(-1)).float().mean())]
for k in cond:v=R[k];say('結果 %-22s ずれ 日%.4f 英%.4f | 一致 日%.1f 英%.1f'%(k,v[:6,0].mean(),v[6:,0].mean(),100*v[:6,1].mean(),100*v[6:,1].mean()))
