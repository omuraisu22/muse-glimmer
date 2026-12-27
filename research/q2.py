exec(open('pre.py').read())
FB=np.memmap('ffn.bin',np.uint8,'r');Hoff=[struct.unpack_from('<IIQ',FB[:4096].tobytes(),88+16*i) for i in range(NL)]
def side(l):
  off=Hoff[l][2];E=6656;a=np.frombuffer(FB[off:off+(3*E+4*NF+16)*4],np.float32).copy();p=off+((3*E+4*NF+16)*4+4095)//4096*4096
  xin,out,con=a[:E],a[E:2*E],a[2*E:3*E];sc,mean,tu,td=[a[3*E+i*NF:3*E+(i+1)*NF] for i in range(4)];thr=a[3*E+4*NF:][:len(FR)]
  def un(k,t):
    r=torch.empty((NF,E),dtype=bf)
    for i in range(0,NF,2048):
      b=torch.from_numpy(FB[p+i*E:p+min(NF,i+2048)*E].reshape(-1,E)[:,k*E//2:(k+1)*E//2].copy()).view(-1,104,32);q=torch.cat((b&15,b>>4),2).view(-1,E).float()-8
      r[i:i+2048]=(q*torch.from_numpy(t[i:i+2048])[:,None]).to(bf)
    return r
  return dict(xin=torch.from_numpy(xin),out=torch.from_numpy(out),con=torch.from_numpy(con),sc=torch.from_numpy(sc),m=torch.from_numpy(mean),thr=thr,u=un(0,tu),d=un(1,td))
h=emb(S).repeat(nc,1,1);use=np.zeros((nc,NL))
for l in range(52):
  t0=time.time();g={n:W(f'blk.{l}.{n}.weight') for n in('attn_norm','attn_q','attn_k','attn_v','attn_q_norm','attn_k_norm','attn_gate','attn_output','post_attention_norm','ffn_norm','post_ffw_norm')}
  for i in range(0,len(h),9):h[i:i+9]=attn(h[i:i+9],g)
  if l>=NL:
    for n in('gate','up','down'):g['ffn_'+n]=K2(l,n) if l<12 else W(f'blk.{l}.ffn_{n}.weight')
    for i in range(0,len(h),9):h[i:i+9]=ffn(h[i:i+9],g)
  else:
    gw,uw,dw=K2(l,'gate'),K2(l,'up'),K2(l,'down');fn,pn=g['ffn_norm'],g['post_ffw_norm']
    x=h[:nq].reshape(-1,6656);y=rms(x)*fn;h[:nq]=(x+rms(lin(F.silu(lin(y,gw))*lin(y,uw),dw),1e-8)*pn).view(nq,Tn,-1);del uw,dw
    z=side(l)
    for c in range(1,nc):
      x=h[c*nq:(c+1)*nq].reshape(-1,6656);y=rms(x)*fn;gg=F.silu(lin(y,gw));a=gg*lin(y*z['xin'],z['u']);s2=gg.abs()*z['sc'];md,k=cond[c][1]
      t=float(z['thr'][FR.index(k)]) if md=='t' else s2.topk(int(NF*k),dim=1,sorted=False)[0].amin(1,keepdim=True)
      kp=s2>=t;use[c,l]=kp.float().mean();o=lin(torch.where(kp,a-z['m'],torch.zeros(1)),z['d'].T)*z['out']+z['con']
      h[c*nq:(c+1)*nq]=(x+rms(o,1e-8)*pn).view(nq,Tn,-1)
    del gw,x,y,gg,a,o,z
  del g
  print(l,'%.0f秒'%(time.time()-t0),np.round(use[1:,l],2).tolist() if l<NL else '',flush=True)
torch.save(h.to(bf),'hq.pt');on=W('output_norm.weight')
for i in range(len(h)):h[i]=rms(h[i])*on
h=h.to(bf)
d,t,o=(Q:=__import__('run')).T['output.weight'],0,0
os.environ['GG']=P;Q.P='/home/claude/dl/q8.gguf';Q.T,Q.B=(Q.header());Q.fd=os.open(Q.P,os.O_RDONLY);O=Q.W('output.weight')
R=np.zeros((nc,nq,3))
for s in range(nq):
  p=S[s]['p'];tg=torch.tensor(S[s]['ids'][p:]);b=F.log_softmax(torch.load(f'ref_seqq.json_{s}.pt').float(),-1)
  for c in range(nc):
    q=F.log_softmax(20*torch.tanh(lin(h[c*nq+s,p-1:Tn-1],O)*0.1961161345243454/20),-1);R[c,s]=[float((b.exp()*(b-q)).sum(-1).mean()),float((q.argmax(-1)==b.argmax(-1)).float().mean()),float(-q.gather(1,tg[:,None]).mean())]
np.save('Rq.npy',R)
for c in range(nc):print('%-14s 使用%.2f KLD 日%.4f 英%.4f | 一致 日%.1f 英%.1f | NLL 日%.3f 英%.3f'%(cond[c][0],use[c].mean(),R[c,:6,0].mean(),R[c,6:,0].mean(),100*R[c,:6,1].mean(),100*R[c,6:,1].mean(),R[c,:6,2].mean(),R[c,6:,2].mean()))
