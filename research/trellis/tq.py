# トレリス符号で重み1枚を圧縮する (H: 入力どうしの関係)
import ctypes,numpy as np,torch,time
_E=ctypes.CDLL('/home/claude/tcq/enc.so');_E.enc_block.restype=ctypes.c_double
_p=lambda t:ctypes.c_void_p(t.data_ptr())
class Fac:  # H = M D M^T (M は対角1の上三角)。前の列の誤差を、後ろの列で打ち消す順番。M は逆順の下三角 L のまま持ち、使う所だけ取り出す
  def __init__(s,Hr):s.L=torch.linalg.cholesky(Hr);del Hr;l=s.L.diagonal().clone();s.L/=l;s.D=(l**2).flip(0).contiguous();s.C=len(l)
  def col(s,a):C=s.C;return (s.L[C-a:,C-a-256:C-a].flip(0,1).contiguous() if a else None),s.L[C-a-256:C-a,C-a-256:C-a].flip(0,1).contiguous(),s.D[a:a+256].contiguous()
def factor(H,a=.05,lam=.05):
  Hr=H.flip(0,1).contiguous();d=Hr.diagonal().clone();Hr*=1-a;Hr.diagonal().copy_(d+lam*d.mean());return Fac(Hr)
def power(H,g,a=.02,lam=.02):  # 成分の大きさのかたよりをならしてから使う (H^g)
  ev,V=torch.linalg.eigh(H);k=(ev/ev.mean()).clamp_min(1e-6)**g;V2=V*k;return factor(V2@V.T,a,lam)
def quant(w,fc,T,iters=2,nt=2,say=None,codes=False):  # 返り値: 戻した重み (, 符号, 倍率)
  R,C=w.shape;Er=torch.empty(R,C);T=torch.as_tensor(T).contiguous();code=torch.empty(R,C//256,64,dtype=torch.uint8) if codes else None;sc=torch.empty(R,C//256)
  for b in range(C//256):
    a=b*256;M1,Mb,Db=fc.col(a);F=(Er[:,:a]@M1) if a else torch.zeros(R,256);W=w[:,a:a+256].contiguous().float();s=torch.zeros(R);c=torch.empty(R,64,dtype=torch.uint8);e=torch.empty(R,256)
    _E.enc_block(_p(W),_p(F),ctypes.c_int64(R),_p(Mb),_p(Db),_p(T),_p(s),_p(c),_p(e),iters,nt);Er[:,a:a+256]=e;sc[:,b]=s
    if codes:code[:,b]=c
  Er+=w;return (Er,code,sc) if codes else Er
