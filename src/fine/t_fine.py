"""fine.c が、glimmer_fine.py の計算と同じ答えになるか (作業場の2層だけのモデルで)"""
import ctypes,os,sys,numpy as np
sys.path.insert(0,'/home/claude/v190')
from q4 import *
import glimmer_fine as gf
L=ctypes.CDLL('/home/claude/muse-glimmer/src/fine/libfine.so');L.fn_bench.restype=ctypes.c_double;f=G/'llama-r'/'muse-fine-F170.bin'
print('層の数',L.fn_open(str(f).encode()));b=np.fromfile(f,np.uint8);l,tau,dy,_,at=struct.unpack_from('<IffIQ',b,64);ROW=3392;cst=torch.from_numpy(b[at:at+NF*8].view('<f4').reshape(NF,2).copy());rows=b[at+NF*8:at+NF*8+NF*ROW].reshape(NF,ROW);sc=rows[:,:12].copy().view('<f4');T=torch.from_numpy
c=dict(bg=T(np.unpackbits(rows[:,64:896],axis=1,bitorder='little')).bool(),bu=T(np.unpackbits(rows[:,896:1728],axis=1,bitorder='little')).bool(),tg=T(sc[:,0].copy()),tu=T(sc[:,1].copy()),td=T(sc[:,2].copy()),dy=dy,ca=cst[:,0],cu=cst[:,1])
d=rows[:,1728:].reshape(NF,52,32);c['qd']=T(np.stack([d>>2*k&3 for k in range(4)],2).reshape(NF,E).astype(np.uint8));F_=gf.Fine(c)
rng=torch.Generator().manual_seed(1);T8=Gguf(Q8);A=Gguf(OLD);w={x:gf.load(A,f'blk.{l}.{x}.weight').to(BF) for x in('ffn_gate','ffn_up')}
Y=torch.load(D+'y-34.pt')['y'].float() if len(sys.argv)<2 else None
for nt,tk in((1,1.),(1,.2),(5,1.),(64,1.)):
    y=Y[:nt];a,u=lin(y,w['ffn_gate']),lin(y,w['ffn_up']);t_=torch.quantile(F_.score(a,u)[:8].flatten()[::7],1-4000*tk/NF);o,m=F_.run(y,a.half().float(),u.half().float(),t_);ref=lab.had(o*rmk.SG[E],1)
    m=F_.score(a,u)>=t_ if True else m;q=(lab.had(y*rmk.SG[E],1)/dy).round().clamp(-127,127).to(torch.int8).numpy().copy();ent=[];tab=np.zeros((78,4),'<u4')
    for bl in range(78):
        tt,jj=torch.where(m[:,bl*256:bl*256+256]);tab[bl]=(len(ent),len(tt),0,0);z=np.zeros(len(tt),dtype=[('j','<u2'),('t','<u2'),('a','<f2'),('u','<f2')]);z['j']=jj+bl*256;z['t']=tt;z['a']=a[tt,jj+bl*256].numpy();z['u']=u[tt,jj+bl*256].numpy();ent.extend(z)
    ent=np.array(ent,dtype=[('j','<u2'),('t','<u2'),('a','<f2'),('u','<f2')]);out=np.zeros((nt,E),'<f4');p=lambda x:x.ctypes.data_as(ctypes.c_void_p)
    for th in(1,2): ms=L.fn_bench(l,nt,p(q),p(tab),p(ent),p(out),th,30 if nt==1 else 3);e=float(((T(out)-ref)**2).sum()/(ref**2).sum());print(f'{nt}語 選んだ数 {len(ent)/nt:.0f} {th}スレッド: 違い {e:.1e}  {ms:.3f}ms (1語 {ms/nt:.3f}、部品1つ {ms*1e6*th/len(ent):.0f}ns)',flush=True)
