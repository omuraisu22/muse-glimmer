# 詰め方の確かめ (CPU): GPU のプログラムと同じ読み方を Python で書いて、undo と同じ重みになるか
import os,sys
os.environ.update(RETUNE_ROOT='/home/claude/v160/rt',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_OUT='/home/claude/v160/rt/out',TR_EMU='/home/claude/v9/emu4.so',TR_EMU6='/home/claude/v160/emu7.so')
sys.path.insert(0,'/home/claude/muse-glimmer/src/pc')
import torch,numpy as np
import glimmer_p15 as p
from glimmer_remake import Enc
e=Enc();g=torch.Generator().manual_seed(0)
def rnd(b,r):
    x=torch.randint(0,4,(b,r,256),dtype=torch.uint8,generator=g);x[:,0::2]&=1;return x
M=0xffffffff
def read(x,R,B,rlo,clo):
    x=x.numpy();W=np.zeros((R,B*256),np.float32)
    for gi in range(R//256):
        for cb in range(B):
            for q in range(8):
                c=cb*8+q
                if rlo>=0:
                    two=gi>=rlo;pair=2*B*(98 if two else 50);wd=4*B+c*(24 if two else 12);base=256*B*(min(gi,rlo)*50+max(gi-rlo,0)*98)
                else:
                    two=cb>=clo;pair=2*(clo*50+(B-clo)*98);wd=4*B+(clo*96+(c-clo*8)*24 if two else c*12);base=128*gi*pair
                hs=[dict(a=[0,0],b=[0,0,0],c=[0,0,0]) for _ in range(2)]
                for i in range(128):
                    r=base+i*pair;q0,q1=x[r+2*cb:r+2*cb+2],x[r+2*B+2*cb:r+2*B+2*cb+2];dd=[]
                    for q_ in (q0,q1):
                        if two:
                            v=int(q_.view(np.uint16)[0]);a_=2.0**(-7.5-(v>>7)*12.5/512);dd.append((a_,a_*2.0**(-(v&127)/32)))
                        else:dd.append((float(q_.view(np.float16)[0]),0))
                    w=[int(v) for v in x[r+wd:r+wd+(24 if two else 12)].view(np.uint32)]
                    for z in range(2 if two else 1):
                        A,Bb,C=w[3*z:3*z+3];h=hs[z];a,b,cc=h['a'],h['b'],h['c']
                        P=[(b[0]^cc[0]^cc[1]^a[1]^b[2],cc[0]^b[1]^a[1],A^cc[0]^a[0]^b[1]^cc[1]^cc[2]),]
                        t=a[0]^b[1]^b[2];P.append((cc[0]^cc[1],Bb^A^t,C^a[1]^t))
                        for o in range(2):
                            T=p.T0 if o==0 else p.T1;d=dd[o][z]
                            idx=[(P[o][0]>>j&1)|(P[o][1]>>j&1)<<1|(P[o][2]>>j&1)<<2 for j in range(32)]
                            for j in range(32):W[gi*256+2*i+o,c*32+int(p.COL[j])]+=T[idx[j]]*d
                        h['a']=[A,a[0]];h['b']=[Bb,b[0],b[1]];h['c']=[C,cc[0],cc[1]]
    return torch.from_numpy(W)
for R,B,k in ((256,2,'1'),(256,2,'2'),(512,2,'r'),(256,3,'c')):
    o1,s1=rnd(B,R),torch.rand(B,R,generator=g)*.01+.005;P=[(o1,s1)];b2,r2={'1':(0,0),'2':(B,R),'r':(B,256),'c':(1,R)}[k];t=s1.clone()
    if b2:
        P.append((rnd(b2,r2),s1[B-b2:,R-r2:]*(.3+.2*torch.rand(b2,r2,generator=g))));t[B-b2:,R-r2:],t2=p.near(s1[B-b2:,R-r2:],P[1][1])
    w=e.undo(1.5,o1,t)
    if b2:w[R-r2:,256*(B-b2):]+=e.undo(1.5,P[1][0],t2);print('   倍率の丸めのずれ 1枚目 %.4f 2枚目 %.4f'%(float((t/s1-1).abs().max()),float((t2/P[1][1]-1).abs().max())))
    x,(rlo,clo)=p.pack(P,R,B);v=read(x,R,B,rlo,clo);print(k,'大きさ',len(x),'rlo',rlo,'clo',clo,'違い %.1e'%float((v-w).abs().max()/w.abs().max()),flush=True)
