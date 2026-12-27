# DLL と同じ計算 (倍率なし) で10層目まで流し、hc6.pt に保存 → ev5.py で採点
exec(open('pre.py').read().replace('seqc.json','seqc2.json'))
os.environ.update(RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so')
sys.path.insert(0,'/mnt/user-data/outputs/sel');import glimmer_retune as gr
GN=('attn_norm','attn_q','attn_k','attn_v','attn_q_norm','attn_k_norm','attn_gate','attn_output','post_attention_norm','ffn_norm','post_ffw_norm');sp=gr.Sparse('/home/claude/sp/ffn4.bin');X=torch.load('fix.pt',weights_only=False)
h=emb(S);m=torch.arange(Tn)[None]>=torch.tensor([s['p'] for s in S])[:,None]
for l in range(NL):
  g={x:W(f'blk.{l}.{x}.weight') for x in GN};h=attn(h,g);wq=[K2(l,x) for x in('gate','up','down')];z=sp.load(l);z.update(X[l]);y=rms(h)*g['ffn_norm'];o=torch.empty_like(y)
  o[~m]=lin(F.silu(lin(y[~m],wq[0]))*lin(y[~m],wq[1]),wq[2]);o[m]=gr.Sparse.run(z,y[m],wq[0]);h=h+rms(o,1e-8)*g['post_ffw_norm']
torch.save(h.to(bf),'hc6.pt')
