# 詰める → 戻す が、圧縮のときの値と同じになるか
import sys,ctypes,numpy as np,torch;sys.path[:0]=['/home/claude/tcq','/home/claude/tcq2','/home/claude/tr3'];import tq3,tq;from pack3 import pack
n=512;torch.manual_seed(0);X=torch.randn(4000,n)@torch.randn(n,n)*.1+torch.randn(4000,n);H=X.T@X/4000;fc=tq.factor(H);w=torch.randn(512,n)*.01*(1+torch.rand(512,1));L=np.load('/home/claude/tcq2/L16.npy');k=127/L[15];LI=np.round(L*k).astype(np.int8);print('段',LI.tolist())
q,own,sc=tq3.quant(w,fc,2,2,True,torch.from_numpy((LI/k).astype(np.float32)));b=pack(own.numpy(),sc.numpy()/k);print(b.shape,(n//256)*66)
D=ctypes.CDLL('/home/claude/tr3/t_dec.so');o=np.empty((512,n),np.int8);o2=np.empty((512,n),np.int8);P=lambda a:a.ctypes.data_as(ctypes.c_void_p);b=np.ascontiguousarray(b);D.dec(P(b),512,n//256,P(LI[8:].copy()),P(o),P(o2))
v=o.reshape(512,-1,256)*(sc.numpy()/k).astype(np.float16).astype(np.float32)[...,None];print('いちばん大きい違い %.1e (重みの最大 %.3f)'%(np.abs(v.reshape(512,n)-q.numpy()).max(),float(w.abs().max())),'2つの読み方が同じか',bool((o==o2).all()),'誤差 %.4f'%float((((q-w)@H)*(q-w)).sum()/((w@H)*w).sum()))
