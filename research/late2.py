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
SETS=[{51},{50,51},{48,49,50,51},{45,46,47},{41,42,43,44},'down','gu'];cond=['Q8 51','Q8 50-51','Q8 48-51','Q8 45-47','Q8 41-44','Q8 down 41-51','Q8 gate/up 41-51'];nc=len(cond);h=h.repeat(nc,1,1)
for l in range(L0,52):
  t0=time.time();g={n:W(f'blk.{l}.{n}.weight') for n in GN}
  for c in range(nc):h[c*nq:(c+1)*nq]=attn(h[c*nq:(c+1)*nq],g)
  A={x:W(f'blk.{l}.ffn_{x}.weight') for x in('gate','up','down')};B8={x:Q.W(f'blk.{l}.ffn_{x}.weight') for x in('gate','up','down')}
  for c in range(nc):
    s_=SETS[c];use={x:(B8 if (s_=='down' and x=='down') or (s_=='gu' and x!='down') or (isinstance(s_,set) and l in s_) else A)[x] for x in A}
    for n in A:g['ffn_'+n]=use[n]
    h[c*nq:(c+1)*nq]=ffn(h[c*nq:(c+1)*nq],g)
  del A,B8,g,use;print(l,'%.0f秒'%(time.time()-t0),flush=True)
torch.save(h.to(bf),'hlate2.pt');on=W('output_norm.weight')
for i in range(len(h)):h[i]=rms(h[i])*on
O=Q.W('output.weight');R=np.zeros((nc,nq,3))
for s in range(nq):
  p=S[s]['p'];tg=torch.tensor(S[s]['ids'][p:]);b=F.log_softmax(torch.load(f'ref_seqq.json_{s}.pt').float(),-1)
  for c in range(nc):
    q=F.log_softmax(20*torch.tanh(lin(h[c*nq+s,p-1:Tn-1],O)*0.1961161345243454/20),-1);R[c,s]=[float((b.exp()*(b-q)).sum(-1).mean()),float((q.argmax(-1)==b.argmax(-1)).float().mean()),float(-q.gather(1,tg[:,None]).mean())]
for c in range(nc):print('%-14s KLD 日%.4f 英%.4f | 一致 日%.1f 英%.1f | NLL 日%.3f 英%.3f'%(cond[c],R[c,:6,0].mean(),R[c,6:,0].mean(),100*R[c,:6,1].mean(),100*R[c,6:,1].mean(),R[c,:6,2].mean(),R[c,6:,2].mean()))
