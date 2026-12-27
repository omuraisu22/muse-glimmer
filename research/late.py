exec(open('pre.py').read().replace('seqc.json','seqc2.json'))
from q8mod import run8 as Q
E=6656;L0=41;GN=('attn_norm','attn_q','attn_k','attn_v','attn_q_norm','attn_k_norm','attn_gate','attn_output','post_attention_norm','ffn_norm','post_ffw_norm')
if os.path.exists('h41.pt'):h=torch.load('h41.pt').float()
else:
  h=emb(S)
  for l in range(L0):
    t0=time.time();g={n:W(f'blk.{l}.{n}.weight') for n in GN};h[:]=attn(h,g)
    for n in('gate','up','down'):g['ffn_'+n]=K2(l,n) if l<12 else W(f'blk.{l}.ffn_{n}.weight')
    h[:]=ffn(h,g);print(l,'%.0f秒'%(time.time()-t0),flush=True)
  torch.save(h.to(bf),'h41.pt')
cond=['そのまま','Q8で全部','12%+平均','6%+平均'];nc=len(cond);h=h.repeat(nc,1,1)
for l in range(L0,52):
  t0=time.time();g={n:W(f'blk.{l}.{n}.weight') for n in GN}
  for c in range(nc):h[c*nq:(c+1)*nq]=attn(h[c*nq:(c+1)*nq],g)
  for n in('gate','up','down'):g['ffn_'+n]=W(f'blk.{l}.ffn_{n}.weight')
  h[:nq]=ffn(h[:nq],g);fn,pn=g['ffn_norm'],g['post_ffw_norm'];del g
  gw,uw,dw=[Q.W(f'blk.{l}.ffn_{x}.weight') for x in('gate','up','down')]
  dn=(dw.float()*pn[:,None]).norm(dim=0);er=[]
  for c in range(1,nc):
    x=h[c*nq:(c+1)*nq].reshape(-1,E);y=rms(x)*fn;gg=F.silu(lin(y,gw));u=lin(y,uw);a=gg*u
    if c==1:sc=((u**2*gg.abs()).sum(0)/(gg.abs().sum(0)+1e-6)).sqrt()*dn;fl=lin(a,dw);o=fl
    else:
      s=gg.abs()*sc;kp=s>=s.topk(int(NF*(.12 if c==2 else .06)),dim=1,sorted=False)[0].amin(1,keepdim=True);m=(a*~kp).sum(0)/((~kp).sum(0)+3);o=lin(torch.where(kp,a,m[None]),dw)
      f2=lin(a,dw);er.append(round(float((((o-f2)*pn)**2).sum(1).div(((f2*pn)**2).sum(1)).median()),3))
    h[c*nq:(c+1)*nq]=(x+rms(o,1e-8)*pn).view(nq,Tn,E)
  del gw,uw,dw,gg,u,a,s,kp,o,f2,fl
  print(l,'%.0f秒'%(time.time()-t0),er,flush=True)
torch.save(h.to(bf),'hlate.pt');on=W('output_norm.weight')
for i in range(len(h)):h[i]=rms(h[i])*on
O=Q.W('output.weight');R=np.zeros((nc,nq,3))
for s in range(nq):
  p=S[s]['p'];tg=torch.tensor(S[s]['ids'][p:]);b=F.log_softmax(torch.load(f'ref_seqq.json_{s}.pt').float(),-1)
  for c in range(nc):
    q=F.log_softmax(20*torch.tanh(lin(h[c*nq+s,p-1:Tn-1],O)*0.1961161345243454/20),-1);R[c,s]=[float((b.exp()*(b-q)).sum(-1).mean()),float((q.argmax(-1)==b.argmax(-1)).float().mean()),float(-q.gather(1,tg[:,None]).mean())]
for c in range(nc):print('%-14s KLD 日%.4f 英%.4f | 一致 日%.1f 英%.1f | NLL 日%.3f 英%.3f'%(cond[c],R[c,:6,0].mean(),R[c,6:,0].mean(),100*R[c,:6,1].mean(),100*R[c,6:,1].mean(),R[c,:6,2].mean(),R[c,6:,2].mean()))
