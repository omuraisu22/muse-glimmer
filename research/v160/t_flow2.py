import os,sys,json
os.environ.update(RETUNE_ROOT='/home/claude/v160/rt',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_OUT='/home/claude/v160/rt/out',TR_EMU='/home/claude/v9/emu4.so',TR_EMU6='/home/claude/v160/emu6.so',RETUNE_DATA='/mnt/user-data/uploads/C:--MuseWorkspace/loop/glimmer-data2.npz',V2_LAYERS='1',V2_TEST='40',TR_BASE='V110',TR_TOKENS='200',TR_FRESH='1',TR_NAME='V161')
sys.path.insert(0,'/home/claude/muse-glimmer/src/pc')
import torch,shutil
shutil.rmtree('/home/claude/v160/rt/out/V161',ignore_errors=True)
import glimmer_remake as r, glimmer_make as gm
from glimmer_core import *
json.dump({f'blk.0.{x}.weight':v for x,v in (('attn_q',1.5625),('attn_gate',2.0625),('attn_k','q4_K'),('attn_v','q5_K'),('attn_output',3.125),('ffn_gate','t8'),('ffn_up','t24'),('ffn_down',sys.argv[1]))},open('/home/claude/v160/rt/loop/v160-plan.json','w'))
rec={}
def fake(self,w,fc,rs,wt=None,top=0,H=None,sweep=None):
    R,C=w.shape;B=C//256;print('   圧縮',tuple(w.shape),rs,'重さ',None if wt is None else tuple(wt.shape),'上',top,flush=True)
    return [(torch.zeros((top if i and top else B,R,256),dtype=torch.uint8),torch.ones((top if i and top else B,R))) for i in range(len(rs))],w*.97
r.Enc.encode=fake
class Fk:
    def __init__(s,h):h.clear();s.L=None;s.Hr=None
gm.Fac=Fk;gm.power=lambda H,g:H
try:r.main()
except FileNotFoundError as e:print('ここまで動いた:',e)
import glob
for f in sorted(glob.glob('/home/claude/v160/rt/out/V161/blk*')):
    q=torch.load(f);print(os.path.basename(f),os.path.getsize(f)//1000,'KB',q.get('r'),[tuple(o.shape) for o,_ in q.get('s',[])],None if q.get('order') is None else q['order'][:3].tolist())
