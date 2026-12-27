# 後ろの正規化の倍率 (post_attention_norm, post_ffw_norm。計算量は変わらない) を、元のモデルの流れに合わせて次元ごとに決め直す
exec(open('pre.py').read().replace('seqc.json','seqc2.json'))
import gc
os.environ.update(RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so')
sys.path.insert(0,'/mnt/user-data/outputs/sel');import glimmer_retune as gr
from q8mod import run8 as Q
E=6656;RK=512;BS=8;Cal=Cal[3:51];nc_=len(Cal);OUTF='nt.pt'
GN=('attn_norm','attn_q','attn_k','attn_v','attn_q_norm','attn_k_norm','attn_gate','attn_output','post_attention_norm','ffn_norm','post_ffw_norm');AT=('attn_q','attn_k','attn_v','attn_gate','attn_output')
sp=gr.Sparse('/home/claude/sp/ffn4.bin');C5=torch.load('cal5.pt',weights_only=False)
ps=torch.tensor([s['p'] if i%2 else 32 for i,s in enumerate(Cal)]+[s['p'] for s in S]);mask=(torch.arange(Tn)[None]>=ps[:,None]);mv=mask.view(-1)
ck=torch.load('nt_st.pt') if os.path.exists('nt_st.pt') else None
if ck:l0,hs,h8,NT=ck
else:hs=emb(Cal+S).to(bf);h8=hs.clone();l0=0;NT=[]
def show(l,tag):
  e=((hs[nc_:].float()-h8[nc_:].float())**2).sum(-1);s=(h8[nc_:].float()**2).sum(-1);m=mask[nc_:];r=(e/s);cs=F.cosine_similarity(hs[nc_:].float(),h8[nc_:].float(),dim=-1);print(l,tag,'答え 中央値 %.4f 向き %.4f | 質問 %.4f | 大きさ %.3f'%(r[m].median(),1-cs[m].median(),r[:,4:][~m[:,4:]].median(),float((hs[nc_:].float()**2).sum(-1)[m].mean()/s[m].mean())),flush=True)
def upd(no,n8,pn):  # no: 足す前の出力 (正規化ずみ)、n8: 元のモデルの出力。hs,h8 を進める
  global hs,h8
  h8=torch.cat([(h8[i:i+BS].float()+n8[i:i+BS].float()*pn).to(bf) for i in range(0,len(h8),BS)])
  a=torch.zeros(E);b=torch.zeros(E)
  for i in range(0,nc_,BS):
    j=min(nc_,i+BS);x=no[i:j,4:].float()*pn;t=h8[i:j,4:].float()-hs[i:j,4:].float();a+=(x*t).sum((0,1));b+=(x*x).sum((0,1))
  ge=((a+.02*b.mean())/(b+.02*b.mean())).clamp(.2,2.);hs=torch.cat([(hs[i:i+BS].float()+no[i:i+BS].float()*pn*ge).to(bf) for i in range(0,len(hs),BS)]);return ge
for l in range(l0,52):
  t0=time.time();g={x:W(f'blk.{l}.{x}.weight') for x in GN};g8=dict(g);g8.update({x:Q.W(f'blk.{l}.{x}.weight') for x in AT});one=torch.ones(E);pa,pf=g['post_attention_norm'],g['post_ffw_norm']
  g['post_attention_norm']=one;g8['post_attention_norm']=one
  def at(h,gg):
    o=torch.empty_like(h)
    for i in range(0,len(h),BS):x=h[i:i+BS].float();o[i:i+BS]=(attn(x,gg)-x).to(bf)
    return o
  ga=upd(at(hs,g),at(h8,g8),pa);fn=g['ffn_norm'];del g,g8
  w8=[Q.W(f'blk.{l}.ffn_{x}.weight') for x in('gate','up','down')]
  n8=torch.empty_like(h8);no=torch.empty_like(hs)
  for i in range(0,len(h8),BS):y=rms(h8[i:i+BS])*fn;n8[i:i+BS]=rms(lin(F.silu(lin(y,w8[0]))*lin(y,w8[1]),w8[2]),1e-8).to(bf)
  del w8;wq=[K2(l,x) if l<12 else W(f'blk.{l}.ffn_{x}.weight') for x in('gate','up','down')];z=None
  if l<11:z=sp.load(l);z.update(out=C5[l]['out'],M=C5[l]['M'],con=C5[l]['con'])
  for i in range(0,len(hs),BS):
    y=rms(hs[i:i+BS])*fn;m=mask[i:i+BS]
    if z is None:o=lin(F.silu(lin(y,wq[0]))*lin(y,wq[1]),wq[2])
    else:
      o=torch.empty_like(y);o[~m]=lin(F.silu(lin(y[~m],wq[0]))*lin(y[~m],wq[1]),wq[2]);o[m]=gr.Sparse.run(z,y[m],wq[0])
    no[i:i+BS]=rms(o,1e-8).to(bf)
  del wq,z;gf=upd(no,n8,pf);NT.append((ga,gf));del no,n8;gc.collect()
  if l%2==1:torch.save((l+1,hs,h8,NT),'nt_st.t');os.replace('nt_st.t','nt_st.pt')
  if l<12 or l%4==3:show(l,'%.0f秒 倍率 注意%.2f FFN%.2f'%(time.time()-t0,float(ga.median()),float(gf.median())))
on=W('output_norm.weight');h=torch.stack([rms(x)*on for x in hs[nc_:]]);O=Q.W('output.weight');R=np.zeros((nq,3))
for s in range(nq):
  p=S[s]['p'];tg=torch.tensor(S[s]['ids'][p:]);b=F.log_softmax(torch.load(f'ref_seqq.json_{s}.pt').float(),-1);q=F.log_softmax(20*torch.tanh(lin(h[s,p-1:Tn-1],O)*0.1961161345243454/20),-1);R[s]=[float((b.exp()*(b-q)).sum(-1).mean()),float((q.argmax(-1)==b.argmax(-1)).float().mean()),float(-q.gather(1,tg[:,None]).mean())]
print('結果 KLD 日%.4f 英%.4f | 一致 日%.1f 英%.1f | NLL 日%.3f 英%.3f'%(R[:6,0].mean(),R[6:,0].mean(),100*R[:6,1].mean(),100*R[6:,1].mean(),R[:6,2].mean(),R[6:,2].mean()))
