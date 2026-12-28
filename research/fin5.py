# late4 の採点: 41〜49層のゲートと up だけを「圧縮の誤差だけ減らす」ように選び直した V110 と、もとの V110
import os,sys,time;os.chdir('/home/claude/sp');sys.path[:0]=['.','/home/claude/why']
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
from lib8 import L8,q8w
from q8mod import run8 as Q
E=6656;hb=torch.load('/home/claude/why/late4.pt',mmap=True)[3].clone();l,hc,hn=torch.load('/home/claude/tcq/late5_0.35.pt',mmap=True);assert l==52;hn=hn.clone();del hc;on=W('output_norm.weight');N=lambda h:rms(h.float())*on;cond={'もとのV110':N(hb),'自作の形式':N(hn)}
J=cond['もとのV110'].abs().amax((0,1)).topk(16)[1];d,ty,o=Q.T['output.weight'];rb=E//32*34;OO=[]
for i in range(0,d[1],16384):j=min(d[1],i+16384);OO.append(L8(deq(Q.rd(Q.B+o+i*rb,(j-i)*rb),(j-i)*E,8,(j-i,E)),J,True))
R={k:np.zeros((nq,3)) for k in cond}
for s in range(nq):
  p=S[s]['p'];tg=torch.tensor(S[s]['ids'][p:]);r=F.log_softmax(torch.load(f'ref_seqq.json_{s}.pt').float(),-1);pr=r.exp()
  for k,h in cond.items():q=F.log_softmax(20*torch.tanh(torch.cat([f(h[s,p-1:Tn-1]) for f in OO],1)*0.1961161345243454/20),-1);R[k][s]=[float((pr*(r-q)).sum(-1).mean()),float((q.argmax(-1)==r.argmax(-1)).float().mean()),float(-q.gather(1,tg[:,None]).mean())]
for k in cond:v=R[k];print('%-8s ずれ 日%.4f 英%.4f | 一致 日%.1f 英%.1f | 当てにくさ 日%.3f 英%.3f'%(k,v[:6,0].mean(),v[6:,0].mean(),100*v[:6,1].mean(),100*v[6:,1].mean(),v[:6,2].mean(),v[6:,2].mean()))
a,b=R['もとのV110'],R['自作の形式'];print('文章ごとのずれの変化 (%)',(100*(b[:,0]/a[:,0]-1)).round(1).tolist());print('文章ごとの一致の変化 (ポイント)',(100*(b[:,1]-a[:,1])).round(1).tolist())
