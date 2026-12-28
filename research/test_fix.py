# 動作確認 (作業場、CPU): 文章32単語×8本、49〜51層だけ。数字に意味はなく、最後まで止まらずに動くかを見る
import os,sys,numpy as np
T=sys.argv[1] if len(sys.argv)>1 else '/home/claude/fix/tst'
os.makedirs(T,exist_ok=True)
os.environ.update(RETUNE_ROOT=T,RETUNE_SPARSE='/home/claude/sp/ffn4.bin',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_DATA='/home/claude/gq/small.npz',RETUNE_OUT=T+'/out',FIX_RES=T+'/res.json',FIX_TEST='32',FIX_L0=os.environ.get('L0','50'),FIX_BEGIN=os.environ.get('BG','48'),FIX_EPOCHS=os.environ.get('EPS','1'),FIX_IQ3=os.environ.get('IQ3','/none'))
sys.path.insert(0,'/home/claude/fix');import glimmer_fix as g
g.main()
