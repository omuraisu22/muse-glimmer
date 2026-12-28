# 列の大きさをそろえる: ずれの採点 (H^.35) は変えずに、列ごとの誤差の配り方だけを変える
import os,sys,time;os.chdir('/home/claude/sp');sys.path[:0]=['.','/home/claude/why','/home/claude/tcq','/home/claude/tcq2']
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
from lib8 import q8w
from q8mod import run8 as Q
import tq,tq3
H,te=torch.load('/home/claude/tcq/h41ffn.pt');ev,V=torch.linalg.eigh(H);es=ev.flip(0).clamp_min(0);Vs=V.flip(1).contiguous();hs=((te@Vs)**2).mean(0);ed=[0,32,512,2048,6656];k=(ev/ev.mean()).clamp_min(1e-6)**.35;HG=(V*k)@V.T;d=H.diagonal();print('列ごとの入力の大きさ 上位',(d/d.mean()).topk(8)[0].round().tolist(),'中央値 %.2f'%float((d/d.mean()).median()))
base=tq.factor(HG,.02,.02)
for x in('ffn_gate','ffn_up'):
  n_=f'blk.41.{x}.weight';sub=torch.arange(3,19968,8)[:2304];w8=q8w(Q,deq,n_)[sub].float();cur=W(n_)[sub].float();r=te@w8.T;s0=float((r**2).sum());v=(w8**2).mean(0)
  def show(tag,q):
    e=((q-w8)@Vs)**2;c=(e.sum(0)*hs);z=[float(c[a:b].sum()) for a,b in zip(ed,ed[1:])];er=float((((te@(q-w8).T))**2).sum())/s0;g=float((((q-w8)@HG)*(q-w8)).sum())
    if tag=='今':show.b=z;show.g=g
    print('%-9s %-26s 出力の誤差 %.4f | 成分ごと (今=1): %.2f %.2f %.2f %.2f | 採点 (H^.35) %.3f'%(x,tag,er,*(a/b for a,b in zip(z,show.b)),g/show.g),flush=True)
  show('今',cur);show('そのまま',tq3.quant(w8,base,2))
  for p in(.5,1.):
    s=(base.D/v).pow(.25*p);s/=s.pow(2).mean().sqrt();show('列そろえ (強さ%.1f)'%p,tq3.quant(w8*s,tq.factor((HG*(1/s)).T*(1/s),.02,.02),2)/s)
