import ctypes,numpy as np,time,sys
L8=ctypes.CDLL('./emu8.so');L7=ctypes.CDLL('/home/claude/v160/emu7.so');g=np.random.default_rng(3);R=512
S0=[17*1.6805/126,37*1.6805/126,65*1.6805/126,1.6805];S1=[8*1.6976/127,40*1.6976/127,67*1.6976/127,1.6976]
lv=np.array([-v for v in S0[::-1]]+S0+[-v for v in S1[::-1]]+S1,np.float32)
p=lambda a:a.ctypes.data_as(ctypes.c_void_p);f=ctypes.c_float
def both(W,M,D,wt,F,r1=1.02,r2=.55,it=2):
    s1,s2=np.zeros(R,np.float32),np.zeros(R,np.float32);o1,o2=np.empty((R,256),np.uint8),np.empty((R,256),np.uint8);E=np.empty_like(W);L8.enc8_rows(p(W),p(F),R,p(M),p(D),p(lv),p(s1),p(s2),p(o1),p(o2),p(E),p(wt),f(r1),f(r2),it);return E,o1,o2,s1,s2
def seq(W,M,D,wt,F):
    q=W;
    for i in(0,1):
        s=np.zeros(R,np.float32);o=np.empty((R,256),np.uint8);E=np.empty_like(W);L7.enc6_rows(p(q),p(F),R,p(M),p(D),p(lv),p(s),p(o),p(E),p(wt),2);q=-E
    return E
W=g.standard_normal((R,256)).astype(np.float32)*.01*np.exp(g.standard_normal((R,1))*.5).astype(np.float32);F=np.zeros_like(W)
for nm in('単純','つながりあり'):
    if nm=='単純':H=np.eye(256)
    else:
        A=g.standard_normal((256,400))*np.exp(-np.arange(256)/60)[:,None];Q,_=np.linalg.qr(g.standard_normal((256,256)));H=Q@A@A.T@Q.T/400+.02*np.eye(256)
    # H = M D M^T、M は対角1の上三角
    C=np.linalg.cholesky(H[::-1,::-1])[::-1,::-1];d=np.diag(C).copy();M=(C/d).astype(np.float32).copy();D=(d**2).astype(np.float32).copy();wt=(1/((W@H)*W).sum(1)).astype(np.float32).copy()
    e=lambda E:float((((E@H)*E).sum(1)*wt).sum()/R)
    t=time.time();a=e(seq(W,M,D,wt,F));t1=time.time();E,o1,o2,s1,s2=both(W,M,D,wt,F);b=e(E);print(nm,'順番 %.4f  いっしょ %.4f (%.0f%%)'%(a,b,100*(b/a-1)),'%.0f秒 %.0f秒'%(t1-t,time.time()-t1),'比 %.2f'%(s2/s1).mean(),flush=True)
    # 選びから戻した重みが、E と合うか
    def lev(o):
        x=np.zeros((R,256),np.float32);st=np.zeros(256,int);import functools
        par=lambda v:np.array([bin(int(i)).count('1')&1 for i in v])
        for k in range(R):
            if k%256==0:st[:]=0
            if k&1:w=st<<2|o[k];i=par(w&0x90)|(par(w&0x264)^(w&1))<<1|(par(w&0x360)^(w>>1&1))<<2;x[k]=lv[8+i]
            else:w=st<<1|o[k];i=par(w&0xe6)|par(w&0x54)<<1|(par(w&0x13c)^(w&1))<<2;x[k]=lv[i]
            st=w&255
        return x
    print('  戻した重みとの違い %.1e'%np.abs(lev(o1)*s1[:,None]+lev(o2)*s2[:,None]-W-E).max(),flush=True)
