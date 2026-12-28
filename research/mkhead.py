import os,sys,ctypes
os.environ.update(RETUNE_ROOT='/tmp/zz',RETUNE_DLL='/home/claude/lc/bt2/bin/libggml-base.so',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_Q8='/home/claude/dl/q8.gguf')
sys.path.insert(0,'/home/claude/v8')
from glimmer_core import *
N=24576;TY=11
keep=np.load('/mnt/user-data/outputs/sel/glimmer-data2.npz')['keep'];K=np.zeros(202048,bool);K[keep]=True;pos=np.full(202048,-1,np.int64);pos[keep]=np.arange(len(keep))
j=np.load('ja.npy');tr=np.load('/home/claude/tr.npy').astype(np.float64);w=.6*(j/j.sum())+.4*(tr/tr.sum());w[~K]=0;w[[200001,200007,200008,200022,200023]]=1
ids=np.sort(np.argsort(-w)[:N]);T8=Gguf(Q8);d=T8.t['output.weight'][0];rb=d[0]//32*34
W=np.empty((N,E),np.float32)
for i in range(0,d[1],16384):
    n=min(16384,d[1]-i);m=(ids>=i)&(ids<i+n)
    W[m]=decode(T8.raw('output.weight',i*rb,n*rb),[d[0],n],8).numpy()[ids[m]-i]
q=LIB.ggml_quantize_chunk;q.restype=ctypes.c_size_t;q.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_void_p]
LIB.ggml_quantize_init.argtypes=[ctypes.c_int];LIB.ggml_quantize_init(TY)
out=np.empty(N*E//256*110,np.uint8);print(q(TY,W.ctypes.data,out.ctypes.data,0,N,E,None),len(out))
r=decode(out,[E,64],TY)[:64] if False else decode(out[:64*E//256*110],[E,64],TY).float().numpy();print('誤差',((r-W[:64])**2).sum()/(W[:64]**2).sum())
with open('/mnt/user-data/outputs/sel/draft-head.bin','wb') as f:f.write(np.array([N,TY],np.int32).tobytes());f.write(pos[ids].astype(np.int64).tobytes());f.write(out.tobytes())
print(os.path.getsize('/mnt/user-data/outputs/sel/draft-head.bin')/2**20)
