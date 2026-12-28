import ctypes,numpy as np,time
V=ctypes.CDLL('/home/claude/tcq2/vit.so');V.vit.restype=ctypes.c_double;P=lambda a:a.ctypes.data_as(ctypes.c_void_p)
CODES={2:(0o5,0o2),3:(0o13,0o4),4:(0o23,0o4),5:(0o45,0o10),6:(0o103,0o24),7:(0o235,0o126),8:(0o515,0o362)}
def run(x,nu,h0,h1,L):i=np.empty(len(x),np.uint8);L=np.ascontiguousarray(L,np.float32);e=V.vit(P(x),len(x),nu,h0,h1,P(L),P(i));return e,i
def train(x,nu,h0,h1,it=12,L=None):
    L=np.array([-2.0,-1.3,-.77,-.25,.25,.77,1.3,2.0],np.float32) if L is None else L
    for k in range(it):
        e,i=run(x,nu,h0,h1,L);c=np.bincount(i,minlength=8);s=np.bincount(i,weights=x,minlength=8);m=s/np.maximum(c,1);m=(m-m[::-1])/2;L=m.astype(np.float32)
    return L
if __name__=='__main__':
    g=np.random.default_rng(0);tr=g.standard_normal(120000).astype(np.float32);te=g.standard_normal(200000).astype(np.float32)
    for nu,(h0,h1) in CODES.items():
        t=time.time();L=train(tr,nu,h0,h1);e,i=run(te,nu,h0,h1,L);n=128;q=sum(run(te[k:k+n],nu,h0,h1,L)[0] for k in range(0,len(te),n))
        print(f'{1<<nu}状態 誤差 {e/(te**2).sum():.4f}  128個ごとに始め直し {q/(te**2).sum():.4f}',np.round(L[4:],3),'%.0f秒'%(time.time()-t),flush=True)
