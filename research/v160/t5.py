import ctypes,numpy as np,time
L=ctypes.CDLL('./emu5.so');g=np.random.default_rng(3);R=2048
S0=[0.0953,0.1982,0.4324,0.567,0.8575,1.0672,1.2562,1.9743];S1=[0.0542,0.1943,0.3767,0.6134,0.813,0.9982,1.2826,1.9673]
lv=np.array([-v for v in S0[::-1]]+S0+[-v for v in S1[::-1]]+S1,np.float32)
W=g.standard_normal((R,256)).astype(np.float32)*.01;F=np.zeros_like(W);M=np.eye(256,dtype=np.float32);D=np.ones(256,np.float32);sc=np.zeros(R,np.float32);own=np.empty((R,256),np.uint8);E=np.empty_like(W);wt=np.full(R,1e4,np.float32)
p=lambda a:a.ctypes.data_as(ctypes.c_void_p);t=time.time();L.enc5_rows(p(W),p(F),R,p(M),p(D),p(lv),p(sc),p(own),p(E),p(wt),2)
print('誤差 %.4f (0.145 くらいなら正しい)'%((E**2).sum()/(W**2).sum()),'own の最大',own[0::2].max(),own[1::2].max(),'%.1f秒'%(time.time()-t))
