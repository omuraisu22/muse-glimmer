exec(open('pre.py').read().replace('seqc.json','seqc2.json'))
C2=Cal[20:44:2]+Cal[44:60:2]+[s for s in S[:4]];hc=emb(C2);print(len(C2));res=[]
for l in range(52):
  g={n:W(f'blk.{l}.{n}.weight') for n in('attn_norm','attn_q','attn_k','attn_v','attn_q_norm','attn_k_norm','attn_gate','attn_output','post_attention_norm','ffn_norm','post_ffw_norm')}
  for i in range(0,len(hc),8):hc[i:i+8]=attn(hc[i:i+8],g)
  for n in('gate','up','down'):g['ffn_'+n]=W(f'blk.{l}.ffn_{n}.weight')
  y=(rms(hc)*g['ffn_norm']).reshape(-1,6656)[::9];dn=(g['ffn_down'].float()*g['post_ffw_norm'][:,None]).norm(dim=0);gg=F.silu(lin(y,g['ffn_gate']));u=lin(y,g['ffn_up']);wu=((u**2*gg.abs()).sum(0)/(gg.abs().sum(0)+1e-6)).sqrt();a=gg*u;fl=lin(a,g['ffn_down'])*g['post_ffw_norm'];s=gg.abs()*wu*dn;kp=s>=s.topk(1200,dim=1,sorted=False)[0].amin(1,keepdim=True);m=(a*~kp).sum(0)/((~kp).sum(0)+3);o=lin((a-m)*~kp,g['ffn_down'])*g['post_ffw_norm'];o=o-o.mean(0);e6=float(((o**2).sum(1)/(fl**2).sum(1)).median())
  b=hc.clone()
  for i in range(0,len(hc),8):hc[i:i+8]=ffn(hc[i:i+8],g)
  r=((hc-b)**2).sum(-1)/(b**2).sum(-1);r=float(r[:,8:].median());res.append((r,e6));print(l,'FFNの大きさ/全体 %.4f  6%%で残る誤差 %.3f  積 %.5f'%(r,e6,r*e6),flush=True)
json.dump(res,open('ratio.json','w'))
