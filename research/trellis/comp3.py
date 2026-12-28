import os,sys,time;os.chdir('/home/claude/sp');sys.path[:0]=['.','/home/claude/why','/home/claude/tcq','/home/claude/tcq2']
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
from lib8 import q8w
from q8mod import run8 as Q
import tq,tq3
H,te=torch.load('/home/claude/tcq/h41ffn.pt');TB=np.load('/home/claude/tcq/T4.npy');ev,V=torch.linalg.eigh(H);ev=ev.flip(0).clamp_min(0);V=V.flip(1).contiguous();hs=((te@V)**2).mean(0);ed=[0,32,512,2048,6656]
for x in('ffn_gate','ffn_up'):
  n_=f'blk.41.{x}.weight';sub=torch.arange(3,19968,8)[:2304];w8=q8w(Q,deq,n_)[sub].float();cur=W(n_)[sub].float();r=te@w8.T;s=float((r**2).sum())
  def show(tag,q,t=0):
    e=((q-w8)@V)**2;c=(e.sum(0)*hs);z=[float(c[a:b].sum()) for a,b in zip(ed,ed[1:])];er=float((((te@(q-w8).T))**2).sum())/s
    if tag=='今':show.b=z
    print('%-9s %-22s 出力の誤差 %.4f | 成分ごと (今=1): %.2f %.2f %.2f %.2f | 重みそのもの %.4f  %.0f秒'%(x,tag,er,*(a/b for a,b in zip(z,show.b)),float(((q-w8)**2).sum()/(w8**2).sum()),t),flush=True)
  show('今',cur)
  for gm in(.35,1):
    k=(ev/ev.mean()).clamp_min(1e-6)**gm;fc=tq.factor((V*k)@V.T,.02,.02)
    t=time.time();show('その1 H^%g'%gm,tq.quant(w8,fc,TB,2,2),time.time()-t);t=time.time();show('その2 H^%g 2回'%gm,tq3.quant(w8,fc,2),time.time()-t);t=time.time();show('その2 H^%g 3回'%gm,tq3.quant(w8,fc,3),time.time()-t)
