import ctypes,torch,numpy as np,time
L=ctypes.CDLL('/home/claude/lc/bt/bin/libggml-cpu.so');L.ggml_cpu_init()
L.muse_hyb_init.argtypes=[ctypes.c_char_p];print('層',L.muse_hyb_init(b'/home/claude/v190/hyb.bin'),'GPU の部品',L.muse_hyb_split(1),L.muse_hyb_split(0))
y,o,k=torch.load('/home/claude/v190/ref.pt');y=y.contiguous();n=len(y);L.muse_hyb_run.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_int]
for nt in(1,7,32,64):
    for th in (1,2):
        u=torch.zeros_like(y);t=time.time()
        for i in range(0,n,nt):
            m=min(nt,n-i);a=y[i:i+m].clone();b=torch.zeros_like(a);L.muse_hyb_run(1,a.data_ptr(),m,b.data_ptr(),th);u[i:i+m]=b
        t=time.time()-t;v=(ctypes.c_double*4)();L.muse_hyb_stat(v);print(nt,'語ずつ',th,'スレッド 違い %.5f  1語 %.3f ms 残す %.4f 候補 %.4f'%(float(((u-o)**2).sum()/(o**2).sum()),t/n*1e3,v[2]/v[1]/9984,v[3]/v[1]/9984))
