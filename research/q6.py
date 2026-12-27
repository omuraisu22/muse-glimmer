exec(open('pre.py').read().replace('seqc.json','seqc2.json'))
SETS=[set(range(5)),set(range(5,11)),{3,4,5,6,7,8,9,10}];KS=[.04,.06,.10];cond=[(f'{int(100*k)}%',k) for k in KS];nc=len(cond);E=6656;RK=512
from q8mod import run8 as Q
FB=np.memmap('ffn3.bin',np.uint8,'r');Hoff=[struct.unpack_from('<IIQ',FB[:4096].tobytes(),88+16*i) for i in range(NL)]
def side(l):
  p=Hoff[l][2];nf=4*E+6*NF+16+RK+3*(NF+E+RK);a=torch.from_numpy(np.frombuffer(FB[p:p+nf*4],np.float32).copy());pos=[0]
  def t(n):pos[0]+=n;return a[pos[0]-n:pos[0]]
  z=dict(xin=t(E),out=t(E),sc=t(NF),tu=t(NF),td=t(NF),thr=t(16),mu=t(E),cr=t(E),ts=t(NF),bi=t(NF),sd=t(NF),ps=t(RK));z['k']=[dict(m=t(NF),con=t(E),ms=t(RK)) for _ in KS]
  q=torch.from_numpy(FB[p+nf*4:p+nf*4+4*RK*E].astype(np.int8).copy()).view(4,RK,E).float();z['P']=q[0]*z['ps'][:,None]
  for k in range(3):z['k'][k]['M']=q[k+1]*z['k'][k]['ms'][:,None]
  r0=p+(nf*4+4*RK*E+4095)//4096*4096;nb=NF*E//8;b=torch.from_numpy(FB[r0:r0+nb].reshape(NF//32,E//8,32).copy()).permute(0,2,1).reshape(NF,E//8);sg=torch.empty((NF,E),dtype=bf)
  for i in range(0,NF,2048):sg[i:i+2048]=((torch.stack([(b[i:i+2048]>>j)&1 for j in range(8)],2).view(-1,E).float()*2-1)*z['ts'][i:i+2048,None]).to(bf)
  z['sg']=sg;r0+=nb;z['tau']=[]
  for k in range(3):
    t_=float(z['thr'][k])/z['sc'].clamp_min(1e-12);v=t_.clamp_min(1.)
    for _ in range(60):v=t_*(1+torch.exp(-v))
    z['tau'].append((v,v-z['bi']-1.5*z['sd']))
  def un(j,s):
    r=torch.empty((NF,E),dtype=bf)
    for i in range(0,NF,2048):
      b=torch.from_numpy(FB[r0+i*E:r0+min(NF,i+2048)*E].reshape(-1,E)[:,j*E//2:(j+1)*E//2].copy()).view(-1,104,32);g=torch.cat((b&15,b>>4),2).view(-1,E).float()-8;r[i:i+2048]=(g*s[i:i+2048,None]).to(bf)
    return r
  z['u']=un(0,z['tu']);z['d']=un(1,z['td']);return z
h=emb(S).repeat(nc,1,1);pr=torch.zeros(nq,Tn,dtype=torch.bool)
for i_,s_ in enumerate(S):pr[i_,:s_['p']]=True
pr=pr.view(-1);use=np.zeros((nc,NL))
for l in range(52):
  t0=time.time();g={n:W(f'blk.{l}.{n}.weight') for n in('attn_norm','attn_q','attn_k','attn_v','attn_q_norm','attn_k_norm','attn_gate','attn_output','post_attention_norm','ffn_norm','post_ffw_norm')}
  for H_ in(h,):
    for i in range(0,len(H_),9):H_[i:i+9]=attn(H_[i:i+9],g)
  if l>=NL:
    for n in('gate','up','down'):g['ffn_'+n]=K2(l,n) if l<12 else W(f'blk.{l}.ffn_{n}.weight')
    for H_ in(h,):
      for i in range(0,len(H_),9):H_[i:i+9]=ffn(H_[i:i+9],g)
  else:
    gw=K2(l,'gate');fn,pn=g['ffn_norm'],g['post_ffw_norm'];z=side(l);dT=z['d'].T.contiguous();uq,dq=K2(l,'up'),K2(l,'down')
    for H_,sl,ci in [(h,slice(c*nq,(c+1)*nq),c) for c in range(3)]:
      x=H_[sl].reshape(-1,E);y=rms(x)*fn;c=0
      if l not in SETS[ci]:o=lin(F.silu(lin(y,gw))*lin(y,uq),dq);H_[sl]=(x+rms(o,1e-8)*pn).view(-1,Tn,E);continue
      g0=lin(y,gw);gg=F.silu(g0);a=gg*lin(y*z['xin'],z['u']);kp=(g0>=z['tau'][c][0])&((lin(y*z['cr'],z['sg'])+(y@z['mu'])[:,None])>=z['tau'][c][1]);use[ci,l]=kp[~pr].float().mean();q=z['k'][c]
      o=(lin((a-q['m'])*kp,dT)+(y@z['P'].T)@q['M']+q['con'])*z['out'];o[pr]=lin(gg[pr]*lin(y[pr],uq),dq);H_[sl]=(x+rms(o,1e-8)*pn).view(-1,Tn,E)
    del gw,z,dT,a,gg,kp
  del g
  print(l,'%.0f秒'%(time.time()-t0),np.round(use[:3,l],3).tolist() if l<NL else '',flush=True)
torch.save(h.to(bf),'hq6.pt');sys.exit()
on=W('output_norm.weight')
for i in range(len(h)):h[i]=rms(h[i])*on
h=h.to(bf)
O=Q.W('output.weight')
R=np.zeros((nc,nq,3))
for s in range(nq):
  p=S[s]['p'];tg=torch.tensor(S[s]['ids'][p:]);b=F.log_softmax(torch.load(f'ref_seqq.json_{s}.pt').float(),-1)
  for c in range(nc):
    q=F.log_softmax(20*torch.tanh(lin(h[c*nq+s,p-1:Tn-1],O)*0.1961161345243454/20),-1);R[c,s]=[float((b.exp()*(b-q)).sum(-1).mean()),float((q.argmax(-1)==b.argmax(-1)).float().mean()),float(-q.gather(1,tg[:,None]).mean())]
np.save('Rq3.npy',R)
for c in range(nc):print('%-14s 使用%.2f KLD 日%.4f 英%.4f | 一致 日%.1f 英%.1f | NLL 日%.3f 英%.3f'%(cond[c][0],use[c].mean(),R[c,:6,0].mean(),R[c,6:,0].mean(),100*R[c,:6,1].mean(),100*R[c,6:,1].mean(),R[c,:6,2].mean(),R[c,6:,2].mean()))
