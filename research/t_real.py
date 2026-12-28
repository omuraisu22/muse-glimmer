# 本物の途中の状態から最後まで流して、前に別の計算で出した値 (V110: 日本語 .3590、英語・コード .2796) と合うかを確かめる
import os,sys,time,numpy as np
T='/home/claude/fix/tst3';os.makedirs(T+'/out',exist_ok=True)
os.environ.update(RETUNE_ROOT=T,RETUNE_SPARSE='/home/claude/sp/ffn4.bin',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_DATA='/home/claude/gq/small.npz',RETUNE_OUT=T+'/out',FIX_L0='49')
sys.path.insert(0,'/home/claude/fix');import importlib.util
sp=importlib.util.spec_from_file_location('g','/home/claude/fix/glimmer_fix_new.py');g=importlib.util.module_from_spec(sp);sp.loader.exec_module(g);import torch
z=np.load(g.DATA);X=torch.load('/home/claude/why/s49.pt')[48:].clone();H=torch.load('/home/claude/sp/nt_st.pt')[2][48:].clone();A,Q=g.Gguf(g.OLD),g.Gguf(g.Q8);t=g.Tail(A,Q,z['keep']);t0=time.time()
r=t.score(t.run(X,{},None),H,z['evp'],None);print('日 %.4f %.1f  英 %.4f %.1f'%(r[:6,0].mean(),100*r[:6,1].mean(),r[6:,0].mean(),100*r[6:,1].mean()),'%.0f秒'%(time.time()-t0))
