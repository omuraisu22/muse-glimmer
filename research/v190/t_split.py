import os,sys,time
os.environ.update(RETUNE_ROOT='/home/claude/v180/rt',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_OUT='/home/claude/v180/rt/out',TR_EMU='/home/claude/v9/emu4.so',TR_EMU6='/home/claude/v160/emu7.so',TR_EMU8='/home/claude/v170/emu8.so',RETUNE_DATA='/mnt/user-data/outputs/sel/glimmer-data2.npz',RETUNE_SPARSE='/home/claude/sp/ffn4.bin',TR_RANK='256')
sys.path.insert(0,'/home/claude/muse-glimmer/src/pc')
import glimmer_split as SPL
from glimmer_core import *
l=int(sys.argv[1]) if len(sys.argv)>1 else 1
z=np.load(DATA);T8=Gguf(Q8);tr=Docs(z,'cal',pick=np.arange(0,123,8));val=Docs(z,'val',pick=np.array([0,9]));uni=np.unique(np.concatenate([tr.ids.ravel(),val.ids.ravel()]));tab=table([(T8,i) for i in uni],uni);X,V=tr.embed(tab),val.embed(tab);del tab
for q in range(l+1):
    t0=time.time();g=norms(T8,q);w={x:T8.w(f'blk.{q}.{x}.weight').to(BF) for x in AT}
    for S in (X,V):
        for k in range(len(S)):S[k]=att(S[k].float(),g,w).to(BF)
    del w
    if q<l:
        w={x:T8.w(f'blk.{q}.{x}.weight').to(BF) for x in FF}
        for S in (X,V):
            for k in range(len(S)):S[k]=ffn(S[k].float(),g,w).to(BF)
        del w
    print(q,'%.0f秒'%(time.time()-t0),flush=True)
def Yg(D,S,ans=False):
    def f():
        for k in range(len(S)):yield from (rms(S[k].float())*g['ffn_norm'])[D.ans(k)&D.use(k,0) if ans else D.use(k)].split(2048)
    return f
Y,YV=Yg(tr,X),Yg(val,V,True);t0=time.time()
a,b,gt,wx,ae,r=SPL.choose(l,T8,g,Y,9984);print('選ぶ',r,'%.0f秒'%(time.time()-t0),flush=True)
c,aux=SPL.cpu_data(l,T8,b,gt,wx,ae);print('見渡し',SPL.look(c,aux,Y),'%.0f秒'%(time.time()-t0),flush=True);del aux
w={x:T8.w(f'blk.{l}.ffn_{x}.weight') for x in('gate','up','down')};w={'ffn_gate':w['gate'][a].to(BF),'ffn_up':w['up'][a].to(BF),'ffn_down':w['down'][:,a].to(BF)}
gpu=lambda y:lin(mid(y,w),w['ffn_down'])
print('見積もり',SPL.fit(c,l,T8,g,gpu,Y,YV),'%.0f秒'%(time.time()-t0),flush=True)
print('大きさ',SPL.write({l:(9984,c)},'/home/claude/v190/hyb.bin'))
y=torch.cat(list(YV()))[:200].float();h=SPL.Half(c);o=h.run(y);torch.save((y,o,h.core(y)),'/home/claude/v190/ref.pt');c={k:(v.cpu() if torch.is_tensor(v) else v) for k,v in c.items()};torch.save(c,'/home/claude/v190/c.pt')
