import numpy as np,ctypes,time,sys
C=ctypes.CDLL('./code.so');C.enc.restype=ctypes.c_double
P=lambda a:a.ctypes.data_as(ctypes.c_void_p) if a is not None else None
def enc(x,T0,T1,L,k0,k1,ring,idx=False):
    n,l=x.shape;o=np.empty((n,l),np.uint16) if idx else None
    e=C.enc(P(x),n,l,P(T0),P(T1),L,k0,k1,ring,P(o));return e/(x**2).sum(),o
def mul1():
    s=(np.arange(65536,dtype=np.uint64)*0x83DCD12D)&0xffffffff;b=(s&255)+((s>>8)&255)+((s>>16)&255)+(s>>24)
    return ((b.astype(np.float64)-510)/147.7).astype(np.float32)   # exl3 と同じ (1/147.7, 中心は 510)
g=np.random.default_rng(0)
if __name__=='__main__':
    T=mul1();print('mul1 平均 %.4f 標準偏差 %.4f'%(T.mean(),T.std()))
    x=g.standard_normal((48,256)).astype(np.float32)
    for K,(a,b) in {1:(1,1),1.5:(1,2),2:(2,2),2.5:(2,3),3:(3,3),3.5:(3,4),4:(4,4)}.items():
        t=time.time();r=[]
        for s in (.90,.95,1.0,1.05):
            y=(x/s).astype(np.float32);r.append((enc(y,T,T,16,a,b,1)[0],s))
        e,s=min(r);print('EXL3 K%.1f 誤差 %.4f (倍率 %.2f) 理論の下限 %.4f  差 %.2f dB  %.1f秒'%(K,e,s,4**-K,10*np.log10(e/4**-K),time.time()-t),flush=True)
