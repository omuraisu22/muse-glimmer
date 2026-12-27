exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
import gc
from q8mod import run8 as Q
CO=['0-10層','0-15層','0-20層'];_,hc,hs=torch.load('split2_st.pt');del hc;gc.collect()
on=W('output_norm.weight');O=Q.W('output.weight');R=np.zeros((4,nq))
for s in range(nq):
  p=S[s]['p'];tg=torch.tensor(S[s]['ids'][p:]);b=F.log_softmax(torch.load(f'ref_seqq.json_{s}.pt').float(),-1);R[3,s]=float(-b.gather(1,tg[:,None]).mean())
  for ks,h in hs:q=F.log_softmax(20*torch.tanh(lin(rms(h[s,p-1:Tn-1].float())*on,O)*0.1961161345243454/20),-1);R[ks[0],s]=float(-q.gather(1,tg[:,None]).mean())
print('文章ごとの NLL (元のモデル)',R[3].round(3))
for k in range(3):print(CO[k],'NLLの増え方 日%+.4f 英%+.4f 全体%+.4f  文章ごと'%((R[k]-R[3])[:6].mean(),(R[k]-R[3])[6:].mean(),(R[k]-R[3]).mean()),(R[k]-R[3]).round(3))
