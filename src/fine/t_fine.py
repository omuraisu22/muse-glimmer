"""fine.c が、glimmer_fine.py の計算と同じ答えになるか (作業場の2層だけのモデルで)。うしろに数を付けると、その行数の y は乱数"""
import ctypes,os,sys,numpy as np
sys.path.insert(0,'/home/claude/v190')
from q4 import *
import glimmer_fine as gf
L=ctypes.CDLL('/home/claude/muse-glimmer/src/fine/libfine.so');L.fn_bench.restype=ctypes.c_double;f=G/'llama-r'/'muse-fine-F170.bin'
print('層の数',L.fn_open(str(f).encode()));b=np.fromfile(f,np.uint8);l,tau,dy,cut,nr,_,at=struct.unpack_from('<IfffIIQ',b,64);ROW=5056;RS=(NF*10+4095)//4096*4096;T=torch.from_numpy
cst=T(b[at:at+NF*8].view('<f4').reshape(NF,2).copy());mp=b[at+NF*8:at+NF*10].view('<u2').astype(np.int64);rows=b[at+RS:at+RS+nr*ROW].reshape(nr,ROW);sc=rows[:,:12].copy().view('<f4');print('RAM に置く部品',nr,'層',l,'しきい値',tau,cut)
ok=mp<nr;un=lambda o:np.stack([rows[:,o:o+1664].reshape(nr,52,32)>>2*k&3 for k in range(4)],2).reshape(nr,E).astype(np.uint8)
def full(x,z=0):
    o=np.full((NF,)+x.shape[1:],z,x.dtype);o[ok]=x[mp[ok]];return T(o)
c=dict(qg=full(un(64),1),qu=full(un(1728),1),qd=full(un(3392),1),tg=full(sc[:,0]),tu=full(sc[:,1]),td=full(sc[:,2]),dy=dy,ca=cst[:,0],cu=cst[:,1]);F_=gf.Fine(c)
T8=Gguf(Q8);A=Gguf(OLD);w={x:gf.load(A,f'blk.{l}.{x}.weight').to(BF) for x in('ffn_gate','ffn_up')};Y=torch.load(D+'y-34.pt')['y'].float()
for nt,tk in((1,1.),(1,.2),(5,1.),(64,1.)):
    y=Y[:nt];a,u=lin(y,w['ffn_gate']),lin(y,w['ffn_up']);a,u=a.half().float(),u.half().float();t_=float(torch.quantile(F_.score(a,u)[:8].flatten()[::7],1-3300*tk/NF))
    o,m,m2=F_.run(y,a,u,t_,cut);ref=o@lab.HAD.new_zeros(0,0) if 0 else lab.had(o*rmk.SG[E],1);q=(lab.had(y*rmk.SG[E],1)/dy).round().clamp(-127,127).to(torch.int8).numpy().copy();ent=[];tab=np.zeros((78,4),'<u4')
    for bl in range(78):
        tt,jj=torch.where(m[:,bl*256:bl*256+256]);tab[bl]=(len(ent),len(tt),0,0);z=np.zeros(len(tt),dtype=[('j','<u2'),('t','<u2'),('a','<f2'),('u','<f2')]);z['j']=jj+bl*256;z['t']=tt;z['a']=a[tt,jj+bl*256].numpy();z['u']=u[tt,jj+bl*256].numpy();ent.extend(z)
    ent=np.array(ent,dtype=[('j','<u2'),('t','<u2'),('a','<f2'),('u','<f2')]);out=np.zeros((nt,E),'<f4');p=lambda x:x.ctypes.data_as(ctypes.c_void_p)
    for th in(1,2): ms=L.fn_bench(l,nt,p(q),p(tab),p(ent),len(ent),p(out),th,30 if nt==1 else 3);e=float(((T(out)-ref)**2).sum()/(ref**2).sum());print(f'{nt}語 選んだ数 {len(ent)/nt:.0f} (down {float(m2.sum())/nt:.0f}) {th}スレッド: 違い {e:.1e}  {ms:.3f}ms (1語 {ms/nt:.3f}、部品1つ {ms*1e6*th/len(ent):.0f}ns)',flush=True)
