import os,sys,json
os.environ.update(RETUNE_ROOT='/home/claude/v160/rt',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_OUT='/home/claude/v160/rt/out',TR_EMU='/home/claude/v9/emu4.so',TR_EMU6='/home/claude/v160/emu6.so',RETUNE_DATA='/mnt/user-data/uploads/C:--MuseWorkspace/loop/glimmer-data2.npz',V2_LAYERS='2',V2_TEST='48',TR_BASE='V110')
sys.path.insert(0,'/home/claude/muse-glimmer/src/pc')
import torch,shutil
shutil.rmtree('/home/claude/v160/rt/out/V160',ignore_errors=True)
import glimmer_remake as r, glimmer_make as gm
from glimmer_core import *
import numpy as np
z=np.load('/mnt/user-data/uploads/C:--MuseWorkspace/loop/glimmer-data2.npz');print({k:z[k].shape for k in z.files})
json.dump({**{f'blk.0.{x}.weight':v for x,v in (('attn_q',1.5625),('attn_gate',2.0625),('attn_k','q4_K'),('attn_v','q5_K'),('attn_output',3.125),('ffn_gate','keep'),('ffn_up',1.5625),('ffn_down','keep'))}},open('/home/claude/v160/rt/loop/v160-plan.json','w'))
def fake(self,w,fc,rs):
    R,C=w.shape;return [(torch.zeros((C//256,R,256),dtype=torch.uint8),torch.ones((C//256,R))) for _ in rs],w*.97
r.Enc.encode=fake
try:r.main()
except FileNotFoundError as e:print('ここまで動いた:',e)
import glob
for f in sorted(glob.glob('/home/claude/v160/rt/out/V160/*')):print(os.path.basename(f),os.path.getsize(f)//1000,'KB')
