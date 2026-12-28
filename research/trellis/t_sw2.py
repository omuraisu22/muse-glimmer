import os,sys;os.environ.update(RETUNE_ROOT='/home/claude/tr3/tt',RETUNE_SPARSE='/home/claude/sp/ffn4.bin',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_DATA='/home/claude/gq/small.npz',RETUNE_OUT='/home/claude/tr3/tt/out',TR_EMU='/home/claude/tcq2/enc3.so',TR_SWEEPS=sys.argv[1])
sys.path.insert(0,'/home/claude/tr3');import glimmer_tr as g,torch,time
H,te=torch.load('/home/claude/tcq/h41ffn.pt',mmap=True);H=H.clone();T8=g.Gguf(g.Q8);A=g.Gguf(g.OLD);t0=time.time();f=g.HRF='/home/claude/tr3/tt/hr.pt'
if not os.path.exists(f):torch.save(g.power(H,.35),f)
Hr=torch.load(f);fc=g.Fac([Hr]);sub=torch.arange(3,19968,8)[:2304]
for x in('ffn_gate','ffn_up'):
    nm=f'blk.41.{x}.weight';w=g.decode(T8.raw(nm),*T8.t[nm][:2])[sub].float();cur=g.decode(A.raw(nm),*A.t[nm][:2])[sub].float();r=te@w.T;e=lambda q:float(((te@(q-w).T)**2).sum()/(r**2).sum());t0=time.time();b=g.encode(w,[(0,fc)]);print(x,'見直し',sys.argv[1],'今 %.4f → %.4f'%(e(cur),e(g.dense(b,torch.float32))),'%.0f秒'%(time.time()-t0),flush=True)
