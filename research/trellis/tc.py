import ctypes,numpy as np,time,os
LB=ctypes.CDLL('/home/claude/tcq/tcq.so');LB.encode.restype=ctypes.c_double
P=lambda a:None if a is None else a.ctypes.data_as(ctypes.c_void_p)
def encode(w,h,T,V,L,bl=256,iters=3,acc=False,sc=None,out=True):
    w=np.ascontiguousarray(w,np.float32);h=np.ascontiguousarray(h,np.float32);R,C=w.shape;T=np.ascontiguousarray(T,np.float32)
    o=np.empty_like(w) if out else None;s=np.zeros(T.shape) if acc else None;c=np.zeros(T.shape) if acc else None
    e=LB.encode(P(w),P(h),ctypes.c_int64(R),ctypes.c_int64(C),bl,V,L,P(T),P(o),P(sc),iters,P(s),P(c));return e,o,s,c
def table(V,L,seed=0):  # はじめの表: 同じ状態から出る枝どうしが散らばるように並べた正規分布の値
    from statistics import NormalDist
    W=1<<L;g=np.random.default_rng(seed)
    if V==1:
        q=np.array([NormalDist().inv_cdf((i+.5)/W) for i in range(W)],np.float32);r=np.zeros(W,int)
        for i in range(W):  # ビットを逆順にして、枝 (下2ビット) が分布の全体に散らばるように
            r[i]=int(format((i*0x9E3779B1>>7)&(W-1)^i,'0%db'%L)[::-1],2)
        idx=np.argsort(np.argsort(r+g.random(W)*.5));return q[idx][None]
    return g.standard_normal((V,W)).astype(np.float32)
def lloyd(w,h,V,L,it=8,T=None,bl=256,say=None,seed=0):
    T=table(V,L,seed) if T is None else T;d=float((h*w**2).sum())
    for k in range(it):
        e,_,s,c=encode(w,h,T,V,L,bl,2,True,out=False)
        if say:say(V,L,k,'%.4f'%(e/d))
        m=c>0;T=np.where(m,s/np.maximum(c,1e-30),T).astype(np.float32)
    return T
