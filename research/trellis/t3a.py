# 256状態16段の符号: 128個ごとに始め直したときの誤差と、段の決め直し
import ctypes,numpy as np,time
L3=ctypes.CDLL('/home/claude/tcq2/enc3.so');L3.seq.restype=ctypes.c_double;P=lambda a:a.ctypes.data_as(ctypes.c_void_p)
L3.setcode(0x48,0x11,0xc0,0x41)
g=np.random.default_rng(0);x=g.standard_normal(1<<19).astype(np.float32);y=g.standard_normal(1<<19).astype(np.float32);L=np.array([-2.078,-1.384,-1.075,-.836,-.608,-.43,-.211,-.116,.116,.211,.43,.608,.836,1.075,1.384,2.078],np.float32)
for k in range(12):
    o=np.empty_like(x);t=time.time();e=L3.seq(P(x),ctypes.c_int64(len(x)),P(L),P(o));dt=time.time()-t;i=np.searchsorted(L,o-1e-6);n=np.bincount(i,weights=x,minlength=16);c=np.bincount(i,minlength=16);v=n/np.maximum(c,1);L=((v-v[::-1])/2).astype(np.float32)
o=np.empty_like(y);e=L3.seq(P(y),ctypes.c_int64(len(y)),P(L),P(o));print('誤差 %.4f (%.1f秒/1億個・1コア)'%(e/(y**2).sum(),dt/len(x)*1e8),np.round(L[8:],3).tolist());np.save('/home/claude/tcq2/L16.npy',L)
