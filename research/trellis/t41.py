# 41層目で試す: 今の重み / 今の形式のまま選び直したもの (late4: ゲート .0204, up .0509) / トレリス
import os,sys,time;os.chdir('/home/claude/sp');sys.path[:0]=['.','/home/claude/why','/home/claude/tcq']
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
import gc
from lib8 import L8,q8w
from q8mod import run8 as Q
import tq,tc
E=6656;BS=3;l=int(os.environ.get('LL','41'));AT=('attn_q','attn_k','attn_v','attn_gate','attn_output');NN=('attn_norm','attn_q_norm','attn_k_norm','post_attention_norm','ffn_norm','post_ffw_norm');n_=lambda x:f'blk.{l}.{x}.weight'
hc=torch.load('cl.pt',mmap=True)[1][:48].clone();hn=torch.load('h41.pt').to(bf);g={x:W(n_(x)) for x in NN};fl=lambda h,i:h[i:i+BS].float()
def heads(x,g,w):
  Bn=len(x);X=x.reshape(-1,E);q=w['attn_q'](X).view(Bn,Tn,32,128).transpose(1,2);k=w['attn_k'](X).view(Bn,Tn,2,128).transpose(1,2);v=w['attn_v'](X).view(Bn,Tn,2,128).transpose(1,2)
  q=rope(rms(q)*g['attn_q_norm']);k=rope(rms(k)*g['attn_k_norm']);o=F.scaled_dot_product_attention(q,k.repeat_interleave(16,1),v.repeat_interleave(16,1),is_causal=True).transpose(1,2).reshape(-1,4096)
  return rms(w['attn_output'](o*torch.sigmoid(w['attn_gate'](X))),1e-8).view(Bn,Tn,E)
J=torch.stack([(rms(fl(h,i))*g['attn_norm']).abs().amax((0,1)) for h in(hc,hn) for i in range(0,len(h),BS)]).amax(0).topk(16)[1];w={x:L8(W(n_(x)),None if x=='attn_output' else J,x=='attn_output') for x in AT}
for h in(hc,hn):
  for i in range(0,len(h),BS):x=fl(h,i);h[i:i+BS]=(x+heads(rms(x)*g['attn_norm'],g,w)*g['post_attention_norm']).to(bf)
del w;yy=lambda h,i:(rms(fl(h,i))*g['ffn_norm']).view(-1,E);H=torch.zeros(E,E);n=0
for i in range(0,len(hc),BS):y=yy(hc,i).view(-1,Tn,E)[:,4:].reshape(-1,E);H.addmm_(y.T,y);n+=len(y)
H/=n;te=torch.cat([yy(hn,i) for i in range(0,len(hn),BS)])[::3];del hc,hn;gc.collect();t0=time.time();MD=tq.factor(H);print('分解 %.1f秒'%(time.time()-t0),flush=True)
torch.save((H,te),'/home/claude/tcq/h41ffn.pt')
g_=np.random.default_rng(3);f='/home/claude/tcq/T4.npy'
if os.path.exists(f):TB=np.load(f)
else:
  tr=[]
  for x in('ffn_gate','ffn_up'):
    a=q8w(Q,deq,n_(x))[torch.from_numpy(np.sort(g_.choice(19968,96,False)))].float().numpy().reshape(-1,256);tr.append(a/np.sqrt((a**2).mean(1,keepdims=True)))
  tr=np.concatenate(tr);t0=time.time();TB=tc.lloyd(tr,np.ones(256,np.float32),4,12,14,say=lambda *a:print(*a,flush=True));np.save(f,TB);print('表 %.0f秒'%(time.time()-t0),flush=True)
for x in('ffn_gate','ffn_up'):
  w8=q8w(Q,deq,n_(x)).float();sub=torch.arange(0,19968,8) if os.environ.get('SUB') else torch.arange(19968);w8=w8[sub];r=te@w8.T;s=float((r**2).sum());er=lambda q:float(((te@q.T-r)**2).sum())/s
  t0=time.time();q,code,sc=tq.quant(w8,MD,TB,2,2,print);print(x,'今 %.4f → トレリス %.4f  (%.0f秒, %d行)'%(er(W(n_(x))[sub].float()),er(q),time.time()-t0,len(sub)),flush=True);del w8,q
