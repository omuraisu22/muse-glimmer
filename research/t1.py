# 45層目のゲートで試す: h41の評価用の文章 → いまは手元の41層目で確認
import sys,os,time;os.chdir('/home/claude/sp');sys.path.insert(0,'.')
exec(open('pre.py').read().replace('seqc.json','seqc2.json'))
from q8mod import run8 as Q
G=ctypes.CDLL('/home/claude/gq/gq.so');E=6656;P_=lambda t:ctypes.c_void_p(t.data_ptr() if hasattr(t,'data_ptr') else t.ctypes.data)
def al(*s):
  n=int(np.prod(s));b=np.empty(n+16,np.float32);o=(-b.ctypes.data%64)//4;return b[o:o+n].reshape(s)
def raw(nm):
  d,t,o=T[nm];n=int(np.prod(d));return np.frombuffer(rd(B+o,n//TY[t][1]*TY[t][2]),np.uint8).copy(),TY[t][0]
def hess(Y,lam=.02,al_=.0):
  H=(Y.T@Y)/len(Y);dg=H.diagonal().clone();H*=1-al_;H[range(E),range(E)]=dg+lam*dg.mean();return H
def pack(H):
  Hp=al(E*E);Hd=al(E*256);H=H.contiguous();G.pack(P_(H),ctypes.c_int64(E),P_(Hp),P_(Hd));return Hp,Hd
def tune(Wf,HP,q,R,sw):
  st=(ctypes.c_double*64)();G.tune(P_(Wf),P_(HP[0]),P_(HP[1]),P_(q),ctypes.c_int64(R),ctypes.c_int64(E),sw,2,st);return [st[i] for i in range(sw+1)]
if __name__=='__main__':
  h=torch.load('h41.pt').float();l=41;g={n:W(f'blk.{l}.{n}.weight') for n in('attn_norm','attn_q','attn_k','attn_v','attn_q_norm','attn_k_norm','attn_gate','attn_output','post_attention_norm','ffn_norm','post_ffw_norm')}
  h=attn(h,g);Y=(rms(h)*g['ffn_norm']).reshape(-1,E);a,b=Y[:3136],Y[3136:]
  w=Q.W('blk.41.ffn_gate.weight')[:2048].float().contiguous();q,ty=raw('blk.41.ffn_gate.weight');rb=len(q)//19968;q=q[:rb*2048].copy();print(ty,rb)
  dq=lambda q:deq(bytearray(q.tobytes()),2048*E,T['blk.41.ffn_gate.weight'][1],(2048,E)).float()
  ref=b@w.T;err=lambda q:float(((b@dq(q).T-ref)**2).mean()/(ref**2).mean());print('元の誤差',err(q))
  for lam,al_ in((.02,.0),(.1,.0),(.1,.3),(.3,.0)):
    HP=pack(hess(a,lam,al_));q2=q.copy();t=time.time();st=tune(w,HP,q2,2048,4);print(lam,al_,'%.0f秒'%(time.time()-t),[round(x/st[0],3) for x in st],'別の文章での誤差',err(q2),flush=True)
