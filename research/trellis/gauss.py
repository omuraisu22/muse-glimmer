import sys;sys.path.insert(0,'/home/claude/tcq');from tc import *
import ctypes
B=ctypes.CDLL('/home/claude/lc/bt/bin/libggml-base.so');B.ggml_quantize_chunk.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_void_p]
g=np.random.default_rng(1);w=g.standard_normal((300,2048)).astype(np.float32);tr=g.standard_normal((400,2048)).astype(np.float32);h=np.ones(2048,np.float32)
for nm,k,bs,by in(('iq1_m',29,256,56),('iq2_xxs',16,256,66),('iq2_xs',17,256,74),('iq2_s',22,256,82),('iq3_xxs',18,256,98)):
    B.ggml_quantize_init(k);b=np.empty(w.size//bs*by,np.uint8);o=np.empty_like(w);t=time.time();B.ggml_quantize_chunk(k,w.ctypes.data,b.ctypes.data,0,len(w),2048,h.ctypes.data);f=getattr(B,'dequantize_row_'+nm);f.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64];f(b.ctypes.data,o.ctypes.data,w.size)
    print(nm,'%.4fビット'%(by*8/bs),'誤差 %.4f'%(((o-w)**2).sum()/(w**2).sum()),'%.1f秒'%(time.time()-t),flush=True)
for V,L in((1,6),(1,8),(1,10),(1,12),(2,10),(2,12),(4,12)):
    t=time.time();T=lloyd(tr[:200],h,V,L,6);e,o,_,_=encode(w,h,T,V,L);t2=time.time();e0=encode(w,h,table(V,L),V,L)[0]
    print('トレリス V%d L%d'%(V,L),'2.0625ビット','誤差 %.4f (表の作り直し前 %.4f)'%(((o-w)**2).sum()/(w**2).sum(),e0/(w**2).sum()),'%.1f秒'%(t2-t),flush=True)
