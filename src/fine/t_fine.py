"""fine.c が、glimmer_fine.py の計算と同じ答えになるか (作業場の2層だけのモデルで)"""
import ctypes,os,sys,numpy as np
sys.path.insert(0,'/home/claude/v190')
from q4 import *
import glimmer_fine as gf
L=ctypes.CDLL('/home/claude/muse-glimmer/src/fine/libfine.so');L.fn_bench.restype=ctypes.c_double;f=G/'llama-r'/'muse-fine-F170.bin';print('層の数',L.fn_open(str(f).encode()))
FL=gf.Load('F170');l=list(FL.t)[0];F_,tau,cut=FL.load(l);nr=FL.t[l][3];at=FL.t[l][4];b=np.fromfile(f,np.uint8);perm=torch.from_numpy(b[at+gf.layout(nr)[0]:][:nr*2].view('<u2').astype(np.int64));fr=b[at+nr*8:][:nr*4].view('<f4');print("RAM に置く部品",nr,"down の足りない分",FL.t[l][5],'層',l,'しきい値',tau,cut,'選ばれる割合 合計 %.0f 上から'%fr.sum(),[round(float(fr[i]),2) for i in(0,1000,2000,4000,8000,nr-1)]);dy=F_.c['dy']
T8=Gguf(Q8);A=Gguf(OLD);w={x:gf.load(A,f'blk.{l}.{x}.weight').to(BF) for x in('ffn_gate','ffn_up')};Y=torch.load(D+'y-34.pt')['y'].float()
for nt,tk in((1,1.),(1,.2),(5,1.),(64,1.)):
    y=Y[:nt];a,u=lin(y,w['ffn_gate']),lin(y,w['ffn_up']);a,u=a.half().float(),u.half().float();t_=float(torch.quantile(F_.score(a,u)[:8].flatten()[::7],1-3300*tk/NF))
    o,m,m2=F_.run(y,a,u,t_,cut);n2=F_.n2;ref=lab.had(o*rmk.SG[E],1);q=(lab.had(y*rmk.SG[E],1)/dy).round().clamp(-127,127).to(torch.int8).numpy().copy();ent=[];tab=np.zeros((78,4),'<u4');m,ap,up=m[:,perm],a[:,perm],u[:,perm]
    for bl in range(nr//256):
        tt,jj=torch.where(m[:,bl*256:bl*256+256]);nh=min(len(tt),max(0,len(tt)//3+bl%5-2));tab[bl]=(len(ent),len(tt)|nh<<16,0,0);z=np.zeros(len(tt),dtype=[('j','<u2'),('t','<u2'),('a','<f2'),('u','<f2')]);z['j']=jj+bl*256;z['t']=tt;z['a']=ap[tt,jj+bl*256].numpy();z['u']=up[tt,jj+bl*256].numpy();ent.extend(z)
    ent=np.array(ent,dtype=[('j','<u2'),('t','<u2'),('a','<f2'),('u','<f2')]);out=np.zeros((nt,E),'<f4');p=lambda x:x.ctypes.data_as(ctypes.c_void_p)
    for th,lead in((1,0),(1,300),(1,3000),(1,20000),(2,0),(2,1000)): ms=L.fn_bench(l,nt,p(q),p(tab),p(ent),len(ent),p(out),th,30 if nt==1 else 3,lead,-1);e=float(((torch.from_numpy(out)-ref)**2).sum()/(ref**2).sum());print(f'{nt}語 選んだ数 {len(ent)/nt:.0f} (down {float(m2.sum())/nt:.0f}、誤差 {n2/nt:.0f}) {th}スレッド 先回り{lead}us: 違い {e:.1e}  {ms:.3f}ms (1語 {ms/nt:.3f}、部品1つ {ms*1e6*th/len(ent):.0f}ns)',flush=True)

    if nt in(1,5):
        for lead,st in((300,100),(300,300),(300,600),(300,1200),(3000,100),(3000,300)):ms=L.fn_bench(l,nt,p(q),p(tab),p(ent),len(ent),p(out),2,20,lead,st);e=float(((torch.from_numpy(out)-ref)**2).sum()/(ref**2).sum());print(f'   時間切れ {st}us (先回り{lead}us): 残った誤差 {e:.3f}  かかった時間 {ms:.3f}ms',flush=True)
