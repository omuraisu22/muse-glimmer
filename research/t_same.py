# t_real の値が前の値とわずかに違う理由を確かめる: 前の計算で出した最後の状態 (late4 の hb) を、新しい採点にかける。
# 同じ値になれば、違いは「採点に使う単語の数」(前: 全部、新: 残した11万語だけ) のせい
import os,sys,time,numpy as np
T='/home/claude/fix/tst3'
os.environ.update(RETUNE_ROOT=T,RETUNE_SPARSE='/home/claude/sp/ffn4.bin',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_DATA='/home/claude/gq/small.npz',RETUNE_OUT=T+'/out',FIX_L0='49')
sys.path.insert(0,'/home/claude/fix');import importlib.util
sp=importlib.util.spec_from_file_location('g','/home/claude/fix/glimmer_fix_new.py');g=importlib.util.module_from_spec(sp);sp.loader.exec_module(g);import torch
z=np.load(g.DATA);H=torch.load('/home/claude/sp/nt_st.pt',mmap=True)[2][48:].clone();hb=torch.load('/home/claude/why/late4.pt',mmap=True)[3].clone();print(hb.shape,H.shape,flush=True)
A,Q=g.Gguf(g.OLD),g.Gguf(g.Q8);t=g.Tail(A,Q,z['keep']);t0=time.time()
r=t.score(hb.to(H.dtype),H,z['evp'],None);print('前の計算の最後の状態を新しい採点で: 日 %.4f %.1f  英 %.4f %.1f'%(r[:6,0].mean(),100*r[:6,1].mean(),r[6:,0].mean(),100*r[6:,1].mean()),'%.0f秒'%(time.time()-t0),flush=True)
