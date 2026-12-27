# 途中経過の確認: 元のモデル(Q8)・20tok/s版・選び直し の3つを13層まで流し、どの単語でずれているかを見る
exec(open('pre.py').read().replace('seqc.json','seqc2.json'))
import glob
os.environ.update(RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so')
sys.path.insert(0,'/mnt/user-data/outputs/sel');import glimmer_retune as gr
from q8mod import run8 as Q
D='/mnt/user-data/uploads/C:--MuseWorkspace/glimmer/retune/';import os
D=D if os.path.isdir(D) else os.path.dirname(glob.glob('/mnt/user-data/uploads/**/blk.13.ffn_up.weight',recursive=True)[0])+'/'
E=6656;GN=('attn_norm','attn_q','attn_k','attn_v','attn_q_norm','attn_k_norm','attn_gate','attn_output','post_attention_norm','ffn_norm','post_ffw_norm');AT=('attn_q','attn_k','attn_v','attn_gate','attn_output')
sp=gr.Sparse('/home/claude/sp/ffn4.bin');ps=torch.tensor([s['p'] for s in S]);mask=torch.arange(Tn)[None]>=ps[:,None]
def nw(l,x,o):
  f=f'{D}blk.{l}.{x}.weight';nm=f'blk.{l}.{x}.weight'
  if not os.path.exists(f):return o
  d,t,_=T[nm];return deq(bytearray(open(f,'rb').read()),int(np.prod(d)),t,(d[1],d[0]))
h8=emb(S);ha=h8.clone();hb=h8.clone()
def show(l,h,n):
  e=((h-h8)**2).sum(-1);s=(h8**2).sum(-1);r=e/s;a=mask
  print(l,n,'全体 %.4f | 先頭4 %.4f | 質問の中央値 %.4f | 答えの中央値 %.4f 平均 %.4f | 大きさの比 %.3f'%(e.sum()/s.sum(),e[:,:4].sum()/s[:,:4].sum(),r[:,4:][~a[:,4:]].median(),r[a].median(),r[a].mean(),float((h**2).sum(-1)[a].mean()/s[a].mean())),flush=True)
for l in range(int(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1].isdigit() else 14):
  g={n:W(f'blk.{l}.{n}.weight') for n in GN};ha=attn(ha,g);gb=dict(g);gb.update({x:nw(l,x,g[x]) for x in AT});hb=attn(hb,gb);g8=dict(g);g8.update({x:Q.W(f'blk.{l}.{x}.weight') for x in AT});h8=attn(h8,g8)
  fo={'ffn_'+x:(K2(l,x) if l<12 else W(f'blk.{l}.ffn_{x}.weight')) for x in('gate','up','down')};z=sp.load(l) if l<11 else None
  def ff(h,f,sparse):
    y=rms(h)*g['ffn_norm'];o=lin(gr.mid(y,f),f['ffn_down'])
    if sparse and z:o=torch.where(mask[...,None],torch.stack([gr.Sparse.run(z,y[i],f['ffn_gate']) for i in range(len(y))]),o)
    return h+rms(o,1e-8)*g['post_ffw_norm']
  ha=ff(ha,fo,True);fb={x:nw(l,x,fo[x]) for x in fo};hb=ff(hb,fb,True);h8=ff(h8,{x:Q.W(f'blk.{l}.{x}.weight') for x in fo},False)
  if l in(2,5,8,9,10,11,12,13):show(l,ha,'20tok/s版');show(l,hb,'選び直し ')
torch.save((ha.to(bf),hb.to(bf),h8.to(bf)),'chk.pt')
