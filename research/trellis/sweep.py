# もう一度見直す: 全部の列を決めたあと、ほかの列の誤差を見ながら、256列ずつ決め直す
import os,sys,time;os.chdir('/home/claude/sp');sys.path[:0]=['.','/home/claude/why','/home/claude/tcq','/home/claude/tcq2']
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
from lib8 import q8w
from q8mod import run8 as Q
import tq,tq3
from tq3 import _E,_p,LEV
H,te=torch.load('/home/claude/tcq/h41ffn.pt');ev,V=torch.linalg.eigh(H);k=(ev/ev.mean()).clamp_min(1e-6)**.35;HG=(V*k)@V.T;d=HG.diagonal().clone();HG*=.98;HG.diagonal().copy_(d+.02*d.mean());base=tq.Fac(HG.flip(0,1).contiguous());E=6656
def ud(Hb):L=torch.linalg.cholesky(Hb.flip(0,1));l=L.diagonal().clone();return (L/l).flip(0,1).contiguous(),(l**2).flip(0).contiguous()
def again(w,q,iters=2):  # 1回の見直し。256行のまとまりごとに、良くなったときだけ採用する
  e=(q-w).clone();n=t=0
  for b in range(E//256):
    a=b*256;s_=slice(a,a+256);Hb=HG[s_,s_];M,D=ud(Hb);g=e@HG[:,s_]-e[:,s_]@Hb;F_=torch.linalg.solve_triangular(M.T,g.T,upper=False).T/D
    # e_b H_bb e_b' + 2 e_b g' = |e_b M + F|_D - 定数、F = g M^-T D^-1
    W_=w[:,s_].contiguous();s=torch.zeros(len(w));c=torch.empty(len(w),256,dtype=torch.uint8);ne=torch.empty(len(w),256);_E.enc_block3(_p(W_),_p(F_.contiguous()),ctypes.c_int64(len(w)),_p(M),_p(D),_p(LEV),_p(s),_p(c),_p(ne),iters,2)
    J=lambda x:(((x@Hb)*x).sum(1)+2*(x*g).sum(1)).view(-1,256).sum(1);ok=(J(ne)<J(e[:,s_].contiguous())).repeat_interleave(256);e[ok,a:a+256]=ne[ok];n+=int(ok.sum())//256;t+=len(ok)//256
  return w+e,n/t
for x in('ffn_gate','ffn_up'):
  n_=f'blk.41.{x}.weight';sub=torch.arange(3,19968,8)[:2304];w8=q8w(Q,deq,n_)[sub].float();cur=W(n_)[sub].float();r=te@w8.T;s0=float((r**2).sum());g0=float((((cur-w8)@HG)*(cur-w8)).sum())
  show=lambda tag,q:print(x,tag,'出力の誤差 %.4f 採点 %.4f'%(float((((te@(q-w8).T))**2).sum())/s0,float((((q-w8)@HG)*(q-w8)).sum())/g0),flush=True)
  t0=time.time();q=tq3.quant(w8,base,2);show('1回目 %.0f秒'%(time.time()-t0),q)
  for i in range(3):t0=time.time();q,ok=again(w8,q);show('見直し%d %.0f秒 (採用 %.0f%%)'%(i+1,time.time()-t0,100*ok),q)
