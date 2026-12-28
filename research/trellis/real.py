import sys;sys.path.insert(0,'/home/claude/tcq');from tc import *
import ctypes,glob
B=ctypes.CDLL('/home/claude/lc/bt/bin/libggml-base.so');B.ggml_quantize_chunk.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_void_p]
KD={'iq2_xxs':(16,66),'iq2_xs':(17,74),'iq2_s':(22,82),'iq3_xxs':(18,98)}
for k,_ in KD.values():B.ggml_quantize_init(k)
def gg(w,h,nm):
    k,by=KD[nm];w=np.ascontiguousarray(w,np.float32);h=np.ascontiguousarray(h,np.float32);b=np.empty(w.size//256*by,np.uint8);o=np.empty_like(w);B.ggml_quantize_chunk(k,w.ctypes.data,b.ctypes.data,0,len(w),w.shape[1],h.ctypes.data);f=getattr(B,'dequantize_row_'+nm);f.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64];f(b.ctypes.data,o.ctypes.data,w.size);return o
def show(f):
    z=np.load(f);w,cur,im,te,cs=z['w'],z['cur'],z['im'],z['te'],z['cs'];n=len(w)//2;T0=te@w[:n].T;s0=(T0**2).sum();er=lambda q:((te@(q-w[:n]).T)**2).sum()/s0
    dg=lambda q:(im*(q-w[:n])**2).sum()/(im*w[:n]**2).sum()
    r=[('いま('+str(z['ty'])+')',cur[:n])]+[(k,gg(w[:n],im,k)) for k in KD]
    s=np.sqrt(np.sqrt((im+1e-12*im.max())/(cs+1e-12*cs.max())));s/=np.sqrt((s**2).mean());ws,hs=w*s,im/s**2
    r.append(('列そろえ+iq2_xxs',gg(ws[:n],hs,'iq2_xxs')/s))
    for V,L in((4,12),(2,12)):
        T=lloyd(w[n:],im,V,L,5);r.append((f'トレリスV{V}L{L}',encode(w[:n],im,T,V,L)[1]))
        T=lloyd(ws[n:],hs,V,L,5);r.append((f'列そろえ+トレリスV{V}L{L}',encode(ws[:n],hs,T,V,L)[1]/s))
    c2=lambda a,b:(np.sqrt(a*b).mean())**2/(a.mean()*b.mean())
    print(f.split('s_')[1][:-4],'(列のばらつき: 1に近いほどそろっている %.2f)'%c2(im,cs));b=er(r[1][1])
    for k,q in r:print('   %-22s 出力の誤差 %.4f [%.2f]  重みの誤差 %.4f'%(k,er(q),er(q)/b,dg(q)),flush=True)
for f in sys.argv[1:]:show(f)
