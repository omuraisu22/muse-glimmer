# 採点の重みづけを変えた選び直しで、成分ごとの誤差がどう変わるか (41層目の up の4096行だけ、すぐ終わる確認)
import os,sys,time
s=open('/home/claude/why/dirs.py').read();exec(s[:s.index("for x in('gate','up'):")])
G=ctypes.CDLL('/home/claude/why/gq2.so');P_=lambda t:ctypes.c_void_p(t.data_ptr() if hasattr(t,'data_ptr') else t.ctypes.data)
i0=src.index('def al(');i1=src.index('def raw');exec(src[i0:i1]);i0=src.index('def pack');i1=src.index('if os.path.exists(ST)');exec(src[i0:i1])
NR=4096;nm=n_('ffn_up');d,t,o=T[nm];raw0=np.frombuffer(rd(B+o,NR*E//256*66),np.uint8).copy();w8=q8w(Q,deq,nm)[:NR].float();dq=lambda q:deq(bytearray(q.tobytes()),NR*E,t,(NR,E)).float()
s_=((w8@V)**2).sum(0)*lt;GR=((0,16),(16,128),(128,512),(512,2048),(2048,E))
def show(k,q):
  e=(((dq(q)-w8)@V)**2).sum(0)*lt;b=(((dq(raw0)-w8)@V)**2).sum(0)*lt
  print('%-26s 全体 %.4f |'%(k,e.sum()/s_.sum()),' '.join('%d-%d: %+.0f%%'%(i+1,j,100*(e[i:j].sum()/b[i:j].sum()-1)) for i,j in GR),'| 513番〜の誤差 %+.0f%%'%(100*(e[512:].sum()/b[512:].sum()-1)),flush=True)
show('今のまま',raw0);evn=ev/ev.mean()
for nme,wt in(('今までの採点',evn),('中間 (平方根)',evn.clamp_min(0)**.5),('4分の1乗',evn.clamp_min(1e-6)**.25),('全部同じ重さ',torch.ones(E))):
  Hh=(V*(wt+.02*wt.mean()))@V.T;t0=time.time();q=raw0.copy();wf=al(NR,E);torch.from_numpy(wf)[:]=w8;tune(wf,pack(Hh.contiguous()),q,NR,4);show(nme,q)
