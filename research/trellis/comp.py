# 成分ごとの誤差 (今の重みを1とした割合): H の重みづけ (H^γ) を変えて比べる
import os,sys,time;os.chdir('/home/claude/sp');sys.path[:0]=['.','/home/claude/why','/home/claude/tcq']
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
from lib8 import q8w
from q8mod import run8 as Q
import tq
H,te=torch.load('/home/claude/tcq/h41ffn.pt');TB=np.load('/home/claude/tcq/T4.npy');ev,V=torch.linalg.eigh(H);ev=ev.flip(0).clamp_min(0);V=V.flip(1).contiguous();hs=((te@V)**2).mean(0);ed=[0,32,512,2048,6656];print('入力の大きさの割合',[round(float(hs[a:b].sum()/hs.sum()),3) for a,b in zip(ed,ed[1:])],flush=True)
for x in('ffn_gate','ffn_up'):
  n_=f'blk.41.{x}.weight';sub=torch.arange(3,19968,8);w8=q8w(Q,deq,n_)[sub].float();cur=W(n_)[sub].float();r=te@w8.T;s=float((r**2).sum())
  def show(tag,q):
    e=((q-w8)@V)**2;c=(e.sum(0)*hs);z=[float(c[a:b].sum()) for a,b in zip(ed,ed[1:])];er=float((((te@(q-w8).T))**2).sum())/s
    if tag=='今':show.b=z
    print('%-9s %-14s 出力の誤差 %.4f | 成分ごと (今=1): 1〜32 %.2f  33〜512 %.2f  513〜2048 %.2f  2049〜 %.2f | 重みそのもの %.4f'%(x,tag,er,*(a/b for a,b in zip(z,show.b)),float(((q-w8)**2).sum()/(w8**2).sum())),flush=True)
  show('今',cur)
  for gm in(1,.75,.5,.25,.125,0):
    k=(ev/ev.mean()).clamp_min(1e-6)**gm;Hm=(V*k)@V.T;MD=tq.factor(Hm,.02,.02 if gm else 0.);show('H^%g'%gm,tq.quant(w8,MD,TB,2,2)[0])
