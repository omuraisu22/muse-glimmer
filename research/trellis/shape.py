# 表の形くらべ: 4096個をばらばらに持つ / 256個の元の表＋状態ごとの符号の反転 / 状態ごとのずらし (GPU で速く読めるように、表を小さくする)
import sys;sys.path.insert(0,'/home/claude/tcq');from tc import *
g=np.random.default_rng(1);tr=g.standard_normal((900,1024)).astype(np.float32);w=g.standard_normal((400,1024)).astype(np.float32);h=np.ones(1024,np.float32)
def fit(tie,untie,B,it=14,seed=0):
    for k in range(it):
        T=tie(B);e,_,s,c=encode(tr,h,T,4,12,256,2,True,out=False);B=untie(B,s,c)
    T=tie(B);e,o,_,_=encode(w,h,T,4,12);return ((o-w)**2).sum()/(w**2).sum(),B
st=np.arange(4096)>>8;by=np.arange(4096)&255
def signs(P):  # P: 16×4 の ±1
    S=P[st].T
    def tie(B):return (B[:,by]*S).astype(np.float32)
    def un(B,s,c):
        n=np.zeros((4,256));m=np.zeros((4,256))
        for v in range(4):np.add.at(n[v],by,s[v]*S[v]);np.add.at(m[v],by,c[v])
        return np.where(m>0,n/np.maximum(m,1e-30),B)
    return tie,un
bits=((np.arange(16)[:,None]>>np.arange(4))&1)*-2.+1
t=time.time();r,_=fit(lambda B:B.astype(np.float32),lambda B,s,c:np.where(c>0,s/np.maximum(c,1e-30),B),table(4,12));print('ばらばら (4096個) %.4f'%r,'%.0f秒'%(time.time()-t),flush=True)
for sd in range(3):
    B0=np.random.default_rng(sd).standard_normal((4,256));r,B=fit(*signs(bits),B0);print('符号の反転 (256個) %.4f'%r,flush=True)
np.save('/home/claude/tcq/B_sign.npy',B)
