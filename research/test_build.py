# 倍率をかけこんだ重みを広げたものが、「もとの重み × 倍率」と同じかを、全部の形式で確かめる
import os,sys,json,numpy as np
T='/home/claude/fix/tst';os.environ.update(RETUNE_ROOT=T,RETUNE_SPARSE='/home/claude/sp/ffn4.bin',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_DATA='/home/claude/gq/small.npz',RETUNE_OUT=T+'/out',FIX_L0='50',FIX_IQ3='/none',BUILD_SPARSE='1')
sys.path.insert(0,'/home/claude/fix');import glimmer_build as b,torch
fx=b.fx;A=fx.Gguf(fx.OLD);rng=np.random.default_rng(0);seen=set()
def dec(x,d,t):return fx.decode(x,d,t).float()
for l in range(52):
  for x in fx.AT+fx.FF:
    nm=f'blk.{l}.{x}.weight';d,t,_=A.t[nm]
    if t in seen:continue
    seen.add(t);R=64;rb=A.size(nm)//d[1];raw=A.raw(nm,0,rb*R);s=np.exp(rng.normal(0,.1,(R,d[0]//256))).astype(np.float32)
    w=dec(raw,[d[0],R],t).view(R,-1,256);v=dec(b.fold(raw,t,R,s),[d[0],R],t).view(R,-1,256);e=float(((v-w*torch.from_numpy(s)[...,None])**2).sum()/(w**2).sum());print(fx.TYPES[t][0],nm,'ずれ %.1e'%e)
os.makedirs(T+'/glimmer',exist_ok=True);P=T+'/j.json';json.dump({'name':'V121','pick':True,'scale':'1組ずつ選ぶ＋細かい倍率の学習'},open(P,'w'))
new=b.build(json.load(open(P)));N=fx.Gguf(fx.G/'Muse-Glimmer-1.5-30B-V121.gguf')
pt=torch.load(fx.OUT/'1組ずつ選ぶ＋細かい倍率の学習.pt',map_location='cpu')['best'];tail=fx.Mat
for l,x in((50,'attn_q'),(50,'ffn_gate'),(51,'ffn_down'),(50,'attn_output')):
  nm=f'blk.{l}.{x}.weight';d,t,_=N.t[nm];plan=json.loads((fx.OUT/'pick.json').read_text());m=plan.get(f"{l}{'注意' if x in fx.AT else 'FFN'}",'');f=fx.OUT/m/nm if m else None;raw=np.fromfile(f,np.uint8) if f and f.exists() else A.raw(nm)
  w=fx.Mat(raw,d,t).get(pt[l]['d_'+x]).float()*torch.exp(pt[l]['s_'+x])[:,None];v=dec(N.raw(nm),d,t);print(nm,fx.TYPES[t][0],m or 'もと','ずれ %.1e'%float(((v-w)**2).sum()/(w**2).sum()))
print(os.popen('du -sh '+T+'/glimmer; ls -la '+T+'/glimmer').read())
