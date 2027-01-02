import os,sys,json,shutil
os.environ.update(RETUNE_ROOT='/home/claude/v180/rt',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_OUT='/home/claude/v180/rt/out',TR_EMU='/home/claude/v9/emu4.so',TR_EMU6='/home/claude/v160/emu7.so',TR_EMU8='/home/claude/v170/emu8.so',RETUNE_DATA='/mnt/user-data/outputs/sel/glimmer-data2.npz',RETUNE_SPARSE='/home/claude/sp/ffn4.bin',V2_LAYERS='2',V2_TEST='40',TR_TOKENS='0',TR_FRESH='1',TR_ROTF='1',TR_C15='0',TR_C20='0',TR_C30='0')
sys.path.insert(0,'/home/claude/muse-glimmer/src/pc');O='/home/claude/v180/rt/out/';L='/home/claude/v180/rt/loop/'
mode=sys.argv[1]
import torch
torch.manual_seed(0)
def clean(*n):
    for f in os.listdir(O):
        if any(f==x or f.startswith(x+'-') for x in n):(shutil.rmtree if os.path.isdir(O+f) else os.remove)(O+f)
if mode in('a','b'):
    N={'a':'V170','b':'V180'}[mode];clean(N);os.environ.update(TR_BASE='V110',TR_NAME=N,TR_PLAN=N+'.json')
    if mode=='b':os.environ.update(TR_SEED='V171',TR_C15='1',TR_C20='1',TR_C30='1')
    import glimmer_remake as r, glimmer_make as gm
    P={}
    for l in(0,1):P.update({f'blk.{l}.{x}.weight':v for x,v in(('attn_q',1.5625),('attn_gate',2.0625),('attn_k','q4_K'),('attn_v','q5_K'),('attn_output',3.0625),('ffn_gate',1.5625 if l else 'keep'),('ffn_up',1.5625 if l else 'keep'),('ffn_down',2.0625 if l else 'keep'))})
    if mode=='b':P.update({'blk.1.ffn_gate.weight':'q2_K','blk.1.ffn_up.weight':'q2_K','blk.1.ffn_down.weight':'q3_K','blk.1.attn_q.weight':2.0625})
    json.dump(P,open(L+N+'.json','w'))
    def fake(self,w,fc,rs,wt=None,top=0,H=None,sweep=None):
        R,C=w.shape;B=C//256;p=[]
        for i,rr in enumerate(rs):
            o=torch.randint(0,4,(B,R,256),dtype=torch.uint8)
            if rr==1.5:o[:,0::2]&=1
            p.append((o,(w.view(R,B,256)**2).mean(2).sqrt().T*(1 if i==0 else .3)))
        return p,w*.97
    r.Enc.encode=fake
    class Fk:
        def __init__(s,h):h.clear();s.L=None;s.Hr=None
    gm.Fac=Fk;gm.power=lambda H,g:H
    try:r.main()
    except FileNotFoundError as e:print('ここまで動いた:',e)
else:
    B_,N=('V170','V171') if mode=='la' else ('V180','V181');clean(N,B_+'-1','cache')
    os.environ.update(TR_BASE=B_,TR_NAME=N,TR_L0='1',TR_CHUNK='4',TR_ROUNDS='1',TR_EVERY='1',TR_AVG='0.95',TR_TRAIN=L+'glimmer-train2.npz')
    if mode=='lb':os.environ['TR_CPU']='2'
    import glimmer_learn as gl
    gl.main()
