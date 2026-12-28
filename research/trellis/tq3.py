# 自作の形式その2で重み1枚を圧縮する (縦の符号、列の順)
import ctypes,numpy as np,torch,sys;sys.path.insert(0,'/home/claude/tcq');from tq import Fac,factor,power
_E=ctypes.CDLL('/home/claude/tcq2/enc3.so');_E.setcode(0x48,0x11,0xc0,0x41);_p=lambda t:ctypes.c_void_p(t.data_ptr());LEV=torch.from_numpy(np.load('/home/claude/tcq2/L16.npy')).float().contiguous()
def quant(w,fc,iters=2,nt=2,codes=False,L=LEV):
  R,C=w.shape;Er=torch.empty(R,C);own=torch.empty(R,C//256,256,dtype=torch.uint8) if codes else None;sc=torch.empty(R,C//256)
  for b in range(C//256):
    a=b*256;M1,Mb,Db=fc.col(a);F=(Er[:,:a]@M1).contiguous() if a else torch.zeros(R,256);W=w[:,a:a+256].contiguous().float();s=torch.zeros(R);c=torch.empty(R,256,dtype=torch.uint8);e=torch.empty(R,256)
    _E.enc_block3(_p(W),_p(F),ctypes.c_int64(R),_p(Mb),_p(Db),_p(L),_p(s),_p(c),_p(e),iters,nt);Er[:,a:a+256]=e;sc[:,b]=s
    if codes:own[:,b]=c
  Er+=w;return (Er,own,sc) if codes else Er
