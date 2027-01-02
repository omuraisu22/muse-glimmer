# 部品しぼりの「残りの見積もり」を、入力の種類 (まとまり) ごとに別の行列にしたら、どれだけ当たるようになるか (作業場での試し)
import os,sys,json,time
os.environ.update(RETUNE_ROOT='/home/claude/v180/rt',RETUNE_Q8='/home/claude/dl/q8.gguf',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so',RETUNE_OUT='/home/claude/v180/rt/out',RETUNE_DATA='/mnt/user-data/outputs/sel/glimmer-data2.npz',RETUNE_SPARSE='/home/claude/sp/ffn4.bin')
sys.path.insert(0,'/home/claude/muse-glimmer/src/pc')
from glimmer_core import *
torch.set_num_threads(2);D='/home/claude/v180/mix/';nm=lambda l,x:f'blk.{l}.{x}.weight';Me=json.load(open('/home/claude/dl/q2k/meta.json'))
def K2(l,x):
    n=nm(l,'ffn_'+x);d,t,b=Me[n];return decode(np.fromfile('/home/claude/dl/q2k/'+n,np.uint8),d[:2],t)
def flow(tests,ntr=170):
    """Q8 の流れで、層 tests の FFN の入力 y、元の出力 t、正確に計算する分 k を集める"""
    z,zt=np.load(DATA),np.load('/mnt/user-data/outputs/sel/glimmer-train2.npz');T8=Gguf(Q8);sp=Sparse(SPARSE)
    Ds=[Docs(z,'cal'),Docs(zt,'tr',pick=np.arange(ntr)),Docs(z,'val')];uni=np.unique(np.concatenate([d.ids.ravel() for d in Ds]));tab=table([(T8,i) for i in uni],uni);XS=[];P_=0
    sz=sum(len(i)*L for d in Ds for i,L in d.b);mm=np.memmap(D+'x.bin',np.int16,'w+',shape=(sz,E))
    for d in Ds:
        o=[]
        for i,L in d.b:v=torch.from_numpy(mm[P_:P_+len(i)*L]).view(BF).view(len(i),L,E);v.copy_(tab(d.ids[i,:L]).to(BF));P_+=len(i)*L;o.append(v)
        XS.append(o)
    del tab;print('語',sz,flush=True)
    from concurrent.futures import ThreadPoolExecutor
    G8=[norms(T8,l) for l in range(max(tests)+1)]
    for l in range(max(tests)+1):
        t0=time.time();g=G8[l];w={x:decode(T8.raw(nm(l,x)),*T8.t[nm(l,x)][:2]).to(BF) for x in AT}
        for S in XS:
            for k in range(len(S)):S[k].copy_(att(S[k].float(),g,w))
        del w;w={x:decode(T8.raw(nm(l,x)),*T8.t[nm(l,x)][:2]).to(BF) for x in FF};s=sp.load(l) if l in tests else None;gk=K2(l,'gate') if s else None;fy,fr=[[open(D+f'{l}-{i}.{c}','wb') if s else None for i in (0,1)] for c in 'yr'];out=[{'y':[],'r':[],'a':[],'t':[],'k':[],'ja':[]},{'y':[],'r':[],'a':[],'t':[],'k':[],'ja':[]}]
        for q,(Dd,S) in enumerate(zip(Ds,XS)):
            for k in range(len(S)):
                x=S[k].float();y=rms(x)*g['ffn_norm'];t=lin(mid(y,w),w['ffn_down'])
                if s:
                    m=Dd.ans(k)&Dd.use(k,0) if q==2 else Dd.use(k)|(Dd.ans(k)&Dd.use(k,0));v,tt=y[m],t[m];c=torch.cat([Sparse.core(s,b,gk)*s['out'] for b in v.split(2048)]);o=out[q==2]
                    fy[q==2].write(v.to(BF).contiguous().view(torch.int16).numpy().tobytes());fr[q==2].write((tt-c).to(BF).contiguous().view(torch.int16).numpy().tobytes());o['a'].append(torch.rsqrt((tt**2).mean(-1)+1e-20));o['ja'].append(torch.from_numpy(Dd.ja[Dd.b[k][0]])[:,None].expand(m.shape)[m])
                    if q==2:o['t'].append(tt.to(BF));o['k'].append(c.to(BF))
                S[k].copy_(x+rms(t,1e-8)*g['post_ffw_norm'])
        if s:
            for h in fy+fr:h.close()
            for i,o in enumerate(out):torch.save({k:torch.cat(v) for k,v in o.items() if v},D+f'{l}-{i}.pt')
            torch.save(g['post_ffw_norm'],D+f'{l}-pn.pt')
        print(l,'%.0f秒'%(time.time()-t0),flush=True);del w,out,s
if __name__=='__main__':flow([int(v) for v in sys.argv[1].split(',')])
