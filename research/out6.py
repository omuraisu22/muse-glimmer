exec(open('pre.py').read())
from q8mod import run8 as Q
keep=torch.tensor(json.load(open('/mnt/user-data/uploads/C:--MuseWorkspace/glimmer-vocab-v110.json'))['V110']);Vn=len(keep)
on=W('output_norm.weight');O=Q.W('output.weight')[keep].contiguous();E=6656;sc=0.1961161345243454
load=lambda f:torch.load(f,weights_only=False).float()
H=load('hc3.pt').view(-1,E);H=rms(H)*on;Te=(rms(load('hq5.pt')[:9].view(-1,E))*on)[::6];ex=lin(Te,O)
mu=torch.zeros(E);cr=torch.zeros(E)
for i in range(0,Vn,8192):w=O[i:i+8192].float();mu+=w.sum(0);cr+=(w**2).sum(0)
mu/=Vn;cr=(cr/Vn-mu**2).sqrt();wt=(H*cr).pow(2).mean(0);od=wt.argsort(descending=True);cap=lambda x:20*torch.tanh(x*sc/20);ce=cap(ex);p=F.log_softmax(ce,-1);tv,ti=p.topk(64,1)
for D in(6656,4608,3584,2560,2048):
  ix=od[:D].sort()[0];ap=torch.empty(len(Te),Vn);x=(Te*cr)[:,ix];wd=wt[ix]
  for i in range(0,Vn,8192):
    w=(O[i:i+8192].float()-mu)/cr;w=w[:,ix];s=(w>=0).float()*2-1;t=(w.abs()*wd).sum(1)/wd.sum();ap[:,i:i+8192]=x@(t[:,None]*s).T
  ap+=(Te@mu)[:,None];ca=cap(ap);cm=ca.amax(1,keepdim=True);print('次元%d 重みの割合%.3f'%(D,float(wd.sum()/wt.sum())),end='')
  for dl in(10,11,12):
    k=ca>=cm-dl;n=k.float().sum(1);hit=k.gather(1,ti);miss=((tv.exp()*~hit).sum(1)/tv.exp().sum(1)).mean();print(' | 範囲%d 候補 平均%.0f 中央%.0f, 上位64のもれ%.5f 1位%.2f%%'%(dl,float(n.mean()),float(n.median()),float(miss),100*float(k.gather(1,ex.argmax(1,keepdim=True)).float().mean())),end='')
  print(flush=True)
