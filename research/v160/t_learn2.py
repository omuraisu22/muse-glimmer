import os,sys,json,time
os.environ.update(RETUNE_ROOT='/home/claude/v160/rt',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_OUT='/home/claude/v160/rt/out',TR_EMU='/home/claude/v9/emu4.so',TR_EMU6='/home/claude/v160/emu7.so',RETUNE_DATA='/mnt/user-data/uploads/C:--MuseWorkspace/loop/glimmer-data2.npz',V2_LAYERS='2',V2_TEST='40',TR_TOKENS='0',TR_FRESH='1',TR_ROTF='1')
sys.path.insert(0,'/home/claude/muse-glimmer/src/pc')
mode=sys.argv[1]
import torch,shutil
torch.manual_seed(0)
if mode=='make':
    os.environ.update(TR_BASE='V110',TR_NAME='V161')
    shutil.rmtree('/home/claude/v160/rt/out/V161',ignore_errors=True)
    import glimmer_remake as r, glimmer_make as gm
    from glimmer_core import *
    P={}
    for l in (0,1):
        P.update({f'blk.{l}.{x}.weight':v for x,v in (('attn_q',1.5625),('attn_gate',2.0625),('attn_k','q4_K'),('attn_v','q5_K'),('attn_output',3.125),('ffn_gate','t8' if l else 'keep'),('ffn_up','t24' if l else 'keep'),('ffn_down','t24' if l else 'keep'))})
    json.dump(P,open('/home/claude/v160/rt/loop/v160-plan.json','w'))
    def fake(self,w,fc,rs,wt=None,top=0,H=None,sweep=None):
        R,C=w.shape;B=C//256;p=[]
        for i,rr in enumerate(rs):
            b=top if i and top else B
            o=torch.randint(0,4,(b,R,256),dtype=torch.uint8)
            if rr==1.5:o[:,0::2]&=1
            s=(w[:,C-b*256:].view(R,b,256)**2).mean(2).sqrt().T*(1 if i==0 else .3);p.append((o,s))
        return p,w*.97
    r.Enc.encode=fake
    class Fk:
        def __init__(s,h):h.clear();s.L=None;s.Hr=None
    gm.Fac=Fk;gm.power=lambda H,g:H
    try:r.main()
    except FileNotFoundError as e:print('ここまで動いた:',e)
else:
    os.environ.update(TR_BASE='V161',TR_NAME='V162',TR_L0='1',TR_CHUNK='4',TR_ROUNDS='1',TR_EVERY='1',TR_TRAIN='/home/claude/v160/rt/loop/glimmer-train2.npz')
    shutil.rmtree('/home/claude/v160/rt/out/V162',ignore_errors=True)
    for f in os.listdir('/home/claude/v160/rt/out'):
        if f.startswith('V161-') or f=='cache':
            q='/home/claude/v160/rt/out/'+f;(shutil.rmtree if os.path.isdir(q) else os.remove)(q)
    import glimmer_learn as gl
    gl.main()
