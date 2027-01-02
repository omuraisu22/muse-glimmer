# 手がかりの量 n と次元 d の比で、LDLQ の誤差 (手がかりに使っていないデータで) がどう変わるか
import numpy as np, sys
rng=np.random.default_rng(0);d=768;R=256
def q2(x,s):  # 2bit 一様でない4段 (正規分布に最適)
    L=np.array([-1.51,-.4528,.4528,1.51])*s[:,None] if np.ndim(s) else np.array([-1.51,-.4528,.4528,1.51])*s
    i=np.abs(x[:,None]-L).argmin(1);return np.take_along_axis(L,i[:,None],1)[:,0]
def ldlq(W,H):
    L=np.linalg.cholesky(H[::-1,::-1])[::-1,::-1]  # H = U U^T (U 上三角)
    U=L/np.diag(L);W=W.copy();E=np.zeros_like(W);s=W.std(1)*1.05
    # 列 0 から順に決め、前の列の誤差を後ろで打ち消す: tr(E H E^T)=sum_j D_j (E_j + sum_{i<j} E_i U_ij)^2
    for j in range(W.shape[1]):
        t=W[:,j]-(E[:,:j]@U[:j,j]);q=q2(t,s);E[:,j]=q-W[:,j]
    return E
for al in (.6,1.,1.4):
    lam=(np.arange(1,d+1)**-al);lam/=lam.mean();Q=np.linalg.qr(rng.standard_normal((d,d)))[0];S=(Q*lam)@Q.T
    W=rng.standard_normal((R,d));tot=np.einsum('ij,jk,ik->',W,S,W)
    err=lambda E:np.einsum('ij,jk,ik->',E,S,E)/tot
    print('スペクトル',al,' 手がかりなし(丸めるだけ) %.4f'%err(ldlq(W,np.eye(d))),' 無限 %.4f'%min(err(ldlq(W,S+r*np.eye(d))) for r in (.003,.01,.03,.1)),flush=True)
    A=np.linalg.cholesky(S)
    for nd in (1.5,3,6,9,15,25,50):
        n=int(nd*d);X=rng.standard_normal((n,d))@A.T;H=X.T@X/n;o=[]
        for r in (.01,.03,.1,.3,1.):o.append((err(ldlq(W,H+r*np.eye(d))),r))
        b=min(o);print('   n/d %4.1f  一番良いならし %.2f  誤差 %.4f   (ならし .03 なら %.4f)'%(nd,b[1],b[0],[e for e,r in o if r==.03][0]),flush=True)
