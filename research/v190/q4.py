import os,sys,time
os.environ.update(RETUNE_ROOT='/home/claude/v180/rt',RETUNE_OUT='/home/claude/v180/rt/out',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_DATA='/mnt/user-data/outputs/sel/glimmer-data2.npz')
sys.path.insert(0,'/home/claude/muse-glimmer/src/pc')
import numpy as np,torch
from glimmer_core import *
import glimmer_lab as lab,glimmer_remake as rmk
from glimmer_ora import hadamard
lab.HAD=hadamard(DEV);rmk.signs();torch.set_num_threads(2)
D='/mnt/user-data/uploads/C:--MuseWorkspace/loop/dump/'
def load8(l,x):
    d={'ffn_gate':[6656,19968],'ffn_up':[6656,19968],'ffn_down':[19968,6656]}[x];return decode(np.fromfile(D+f'q8-{l}-{x}.bin',np.uint8),d,8)
def near(x,b=4,wt=None):  # 行ごとの倍率。wt: 列の重さ
    o=torch.empty_like(x);hi=2**(b-1);wt=1. if wt is None else wt
    for i in range(0,len(x),2048):
        v=x[i:i+2048];mx,best=v.abs().amax(1).clamp_min(1e-12),None
        for k in range(14):
            q=(v/(mx*(.15+.9*k/13)/(hi-1))[:,None]).round().clamp(-hi,hi-1);a,c=(q*v*wt).sum(1),(q*q*wt).sum(1)+1e-20;e=-a*a/c;r=q*(a/c)[:,None]
            best=(e,r) if best is None else (torch.minimum(e,best[0]),torch.where((e<best[0])[:,None],r,best[1]))
        o[i:i+2048]=best[1]
    return o
