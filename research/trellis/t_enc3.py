import sys,ctypes,numpy as np,torch,time;sys.path[:0]=['/home/claude/tcq','/home/claude/tcq2','/home/claude/tr3'];import tq3,tq
n=512;R=512;torch.manual_seed(0);X=torch.randn(4000,n)@torch.randn(n,n)*.1+torch.randn(4000,n);H=X.T@X/4000;fc=tq.factor(H);w=torch.randn(R,n)*.01*(1+torch.rand(R,1));P=lambda t:ctypes.c_void_p(t.data_ptr());L=tq3.LEV
t0=time.time();q,own,sc=tq3.quant(w,fc,2,2,True);t1=time.time();E=ctypes.CDLL('/home/claude/tr3/emu3.so');Er=torch.empty(R,n);o2=torch.empty(R,n//256,256,dtype=torch.uint8);s2=torch.empty(R,n//256)
for b in range(n//256):
    a=b*256;M1,Mb,Db=fc.col(a);F=(Er[:,:a]@M1).contiguous() if a else torch.zeros(R,256);W=w[:,a:a+256].contiguous();s=torch.zeros(R);c=torch.empty(R,256,dtype=torch.uint8);e=torch.empty(R,256)
    E.enc3_rows(P(W),P(F),R,P(Mb),P(Db),P(L),P(s),P(c),P(e),2);Er[:,a:a+256]=e;o2[:,b]=c;s2[:,b]=s
q2=Er+w;f=lambda q:float((((q-w)@H)*(q-w)).sum()/((w@H)*w).sum());print('誤差 %.5f / %.5f'%(f(q),f(q2)),'同じ選びの割合 %.4f'%float((own==o2).float().mean()),'倍率の違い %.1e'%float((sc/s2-1).abs().max()),'%.1f秒 %.1f秒'%(t1-t0,time.time()-t1))
