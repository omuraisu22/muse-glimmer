# 注意の重み (q, k, gate) で、縦の符号がうまくいかない理由と直し方をさがす: 列の大きさをそろえる
import os,sys,time;os.chdir('/home/claude/sp');sys.path[:0]=['.','/home/claude/why','/home/claude/tcq','/home/claude/tcq2']
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
from lib8 import q8w
from q8mod import run8 as Q
import tq,tq3
E=6656;l,hc,hn=torch.load('/home/claude/tcq/late5_0.35.pt',mmap=True);print('層',l);n_=lambda x:f'blk.{l}.{x}.weight';an=W(n_('attn_norm'));TB=np.load('/home/claude/tcq/T4.npy')
H=torch.zeros(E,E);n=0
for i in range(0,48,3):y=(rms(hc[i:i+3].float())*an)[:,4:].reshape(-1,E);H.addmm_(y.T,y);n+=len(y)
H/=n;te=(rms(hn.float())*an).reshape(-1,E)[::3];d=H.diagonal();print('列ごとの入力の大きさ: 上位8列',(d/d.mean()).topk(8)[0].round().tolist(),'中央値 %.2f'%float((d/d.mean()).median()))
ev,V=torch.linalg.eigh(H);k=(ev/ev.mean()).clamp_min(1e-6)**.35;HG=(V*k)@V.T;fc=tq.factor(HG,.02,.02)
for x in('attn_gate','attn_q','attn_k'):
  w8=q8w(Q,deq,n_(x)).float();w8=w8[:1024] if len(w8)>1024 else w8;cur=W(n_(x)).float()[:len(w8)];r=te@w8.T;s=float((r**2).sum());er=lambda q:float((((te@(q-w8).T))**2).sum())/s
  print(x,TY[T[n_(x)][1]][0],'今 %.4f'%er(cur),'横 %.4f'%er(tq.quant(w8,fc,TB,2,2)),'縦 %.4f'%er(tq3.quant(w8,fc,2)),flush=True)
  v=(w8**2).mean(0)
  for nm,D in(('H の対角',H.diagonal()),('H^.35 の D',fc.D)):
    g=0;m=0
    for b in range(0,E,256):a,c=D[b:b+256],v[b:b+256];g+=float((a*c).sqrt().sum()**2);m+=float(a.sum()*c.sum())
    sc=(D/v).pow(.25);sc/=sc.pow(2).mean().sqrt();H2=(H*(1/sc)).T*(1/sc)
    for gm in(.35,1):
      e2,V2=torch.linalg.eigh(H2);k2=(e2/e2.mean()).clamp_min(1e-6)**gm;f2=tq.factor((V2*k2)@V2.T,.02,.02);print('   列そろえ',nm,'(計算上 ×%.2f)'%(g/m),'H^%g'%gm,'縦 %.4f'%er(tq3.quant(w8*sc,f2,2)/sc),flush=True)
