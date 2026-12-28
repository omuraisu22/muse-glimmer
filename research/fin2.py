# 最後の答えのずれを比べる。取り戻す版は、どんな種類のずれが悪さをしているかも分ける
import os,sys,time;os.chdir('/home/claude/sp');sys.path[:0]=['.','/home/claude/why']
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
from lib8 import L8,q8w
from q8mod import run8 as Q
E=6656;l,h8,hd,hc,he,REC=torch.load('/home/claude/why/st52.pt',weights_only=False);assert l==52;NC=len(h8)-len(S);on=W('output_norm.weight')
N=lambda h:rms(h.float())*on
c8,cd=N(h8[:NC])[:,4:].reshape(-1,E),N(hd[:NC])[:,4:].reshape(-1,E);T8,Td,Tc,Te=N(h8[NC:]),N(hd[NC:]),N(hc),N(he)
mu8,mud=c8.mean(0),cd.mean(0)
P=torch.pca_lowrank(c8-mu8,q=1024,center=False,niter=3)[2];a,b=(c8-mu8)@P,(cd-mud)@P;gn=(a*b).sum(0)/(a*a).sum(0);print('取り戻す版: きれいな状態の主な方向ごとの大きさの比  上位16 %.2f  17-128 %.2f  129-512 %.2f  513-1024 %.2f'%tuple(float(gn[i:j].mean()) for i,j in((0,16),(16,128),(128,512),(512,1024))),flush=True)
for nm,t in(('基準',Tc),('誤差だけ減',Te),('取り戻す',Td)):
  a,b=(T8.reshape(-1,E)-mu8)@P,(t.reshape(-1,E)-t.reshape(-1,E).mean(0))@P;q=(a*b).sum(0)/(a*a).sum(0);print('評価の文章での大きさの比 (主な方向→細かい方向) %s  1-16 %.2f  17-128 %.2f  129-512 %.2f  513-1024 %.2f'%((nm,)+tuple(float(q[i:j].mean()) for i,j in((0,16),(16,128),(128,512),(512,1024)))),flush=True)
cond={'元のモデル':T8,'基準(20tok/s版)':Tc,'取り戻す分を入れた':Td,'圧縮の誤差だけ25%減':Te,'取り戻す分+共通のずれを直す':Td-mud+mu8}
gg=gn.clamp(.2,2.);cond['取り戻す分+共通+縮みも直す']=(Td-mud)+((Td-mud)@P*(1/gg-1))@P.T+mu8
J=T8.abs().amax((0,1)).topk(16)[1];d,ty,o=Q.T['output.weight'];rb=E//32*34;OO=[]
for i in range(0,d[1],16384):
  j=min(d[1],i+16384);OO.append(L8(deq(Q.rd(Q.B+o+i*rb,(j-i)*rb),(j-i)*E,8,(j-i,E)),J,True))
O=lambda x:torch.cat([f(x) for f in OO],1)
R={k:np.zeros((nq,6)) for k in cond}
for s in range(nq):
  p=S[s]['p'];tg=torch.tensor(S[s]['ids'][p:]);r=F.log_softmax(torch.load(f'ref_seqq.json_{s}.pt').float(),-1);pr=r.exp();H8=-(pr*r).sum(-1);top=pr.amax(-1)
  for k,h in cond.items():
    q=F.log_softmax(20*torch.tanh(O(h[s,p-1:Tn-1])*0.1961161345243454/20),-1);pq=q.exp()
    R[k][s]=[float((pr*(r-q)).sum(-1).mean()),float((q.argmax(-1)==r.argmax(-1)).float().mean()),float(-q.gather(1,tg[:,None]).mean()),float(-(pq*q).sum(-1).mean()),float(pq.amax(-1).mean()),float(pq.gather(1,r.argmax(-1)[:,None]).mean())]
np.save('/home/claude/why/R.npy',np.stack([R[k] for k in cond]))
for k in cond:
  v=R[k];print('%-18s ずれ 日%.3f 英%.3f | 一致 日%.1f 英%.1f | 当てにくさ 日%.3f 英%.3f | 迷い 日%.2f 英%.2f | 1位の自信 日%.3f 英%.3f | 元の1位への確率 日%.3f 英%.3f'%(k,v[:6,0].mean(),v[6:,0].mean(),100*v[:6,1].mean(),100*v[6:,1].mean(),v[:6,2].mean(),v[6:,2].mean(),v[:6,3].mean(),v[6:,3].mean(),v[:6,4].mean(),v[6:,4].mean(),v[:6,5].mean(),v[6:,5].mean()),flush=True)
