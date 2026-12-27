# cal5 の状態 (10層目まで) から先を今のモデルのまま流して採点
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
from q8mod import run8 as Q
E=6656;GN=('attn_norm','attn_q','attn_k','attn_v','attn_q_norm','attn_k_norm','attn_gate','attn_output','post_attention_norm','ffn_norm','post_ffw_norm')
h=torch.load(os.environ.get('HC','hc5.pt')).float()
for l in range(NL,52):
  g={n:W(f'blk.{l}.{n}.weight') for n in GN};h=attn(h,g)
  for n in('gate','up','down'):g['ffn_'+n]=K2(l,n) if l<12 else W(f'blk.{l}.ffn_{n}.weight')
  h=ffn(h,g)
  if l%8==0:print(l,flush=True)
torch.save(h.to(bf),'hf_'+os.environ.get('HC','hc5.pt'));del g;import gc;gc.collect()
on=W('output_norm.weight');h=torch.stack([rms(x)*on for x in h]);O=Q.W('output.weight');R=np.zeros((nq,3))
for s in range(nq):
  p=S[s]['p'];tg=torch.tensor(S[s]['ids'][p:]);b=F.log_softmax(torch.load(f'ref_seqq.json_{s}.pt').float(),-1);q=F.log_softmax(20*torch.tanh(lin(h[s,p-1:Tn-1],O)*0.1961161345243454/20),-1);R[s]=[float((b.exp()*(b-q)).sum(-1).mean()),float((q.argmax(-1)==b.argmax(-1)).float().mean()),float(-q.gather(1,tg[:,None]).mean())]
print('結果 KLD 日%.4f 英%.4f | 一致 日%.1f 英%.1f | NLL 日%.3f 英%.3f'%(R[:6,0].mean(),R[6:,0].mean(),100*R[:6,1].mean(),100*R[6:,1].mean(),R[:6,2].mean(),R[6:,2].mean()))
