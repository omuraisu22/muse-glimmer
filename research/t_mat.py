# 新しい置き方で広げた重みが、前と同じになるかを確かめる
import os,sys,time,numpy as np
T='/home/claude/fix/tst2';os.makedirs(T+'/out',exist_ok=True)
os.environ.update(RETUNE_ROOT=T,RETUNE_SPARSE='/home/claude/sp/ffn4.bin',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_DATA='/home/claude/gq/small.npz',RETUNE_OUT=T+'/out',FIX_L0='50')
sys.path.insert(0,'/home/claude/fix');import glimmer_fix as g,torch
A=g.Gguf(g.OLD)
for nm in('blk.41.attn_q.weight','blk.45.attn_q.weight','blk.50.attn_v.weight','blk.51.attn_v.weight','blk.47.attn_output.weight','blk.51.attn_q.weight','blk.43.attn_q.weight','blk.50.attn_q.weight','blk.41.ffn_gate.weight'):
  d,t,_=A.t[nm];raw=A.raw(nm);w=g.decode(raw,d,t).float();m=g.Mat(nm,raw,d,t);v=m.get().float();sd=torch.randn(d[1],d[0]//256)*.1;u=m.get(sd).float();ww=(w.view(d[1],-1,256)*torch.exp(sd)[...,None]).view(w.shape)
  print(nm,g.TYPES[t][0],'誤差 %.1e  倍率つき %.1e'%(float(((v-w)**2).sum()/(w**2).sum()),float(((u-ww)**2).sum()/(ww**2).sum())))
