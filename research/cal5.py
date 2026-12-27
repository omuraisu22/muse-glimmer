# 効いている部品だけの計算の「残りの見積もり」を、元のモデルの流れに引き戻すように決め直す (閉ループ)
exec(open('pre.py').read().replace('seqc.json','seqc2.json'))
import gc
os.environ.update(RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_DLL='/home/claude/lc/bt/bin/libggml-base.so')
sys.path.insert(0,'/mnt/user-data/outputs/sel');import glimmer_retune as gr
from q8mod import run8 as Q
E=6656;JD=2240;RK=512;BS=8;OUTF='cal5.pt'
GN=('attn_norm','attn_q','attn_k','attn_v','attn_q_norm','attn_k_norm','attn_gate','attn_output','post_attention_norm','ffn_norm','post_ffw_norm');AT=('attn_q','attn_k','attn_v','attn_gate','attn_output')
sp=gr.Sparse('/home/claude/sp/ffn4.bin')
ps=torch.tensor([s['p'] if i%2 else 32 for i,s in enumerate(Cal)]+[s['p'] for s in S]);mask=(torch.arange(Tn)[None]>=ps[:,None]);nc_=len(Cal);fit=mask.clone();fit[nc_:]=False;fv=fit.view(-1);mv=mask.view(-1)
ST=torch.load(OUTF,weights_only=False) if os.path.exists(OUTF) else []
hs=emb(Cal+S).to(bf);h8=hs.clone();n=len(mv);HS=hs.view(-1,E);H8=h8.view(-1,E);BB=1792
def show(l,tag,h):
  e=((h[nc_:].float()-h8[nc_:].float())**2).sum(-1);s=(h8[nc_:].float()**2).sum(-1);m=mask[nc_:];r=(e/s)[m];print(l,tag,'答えのずれ 中央値 %.4f 平均 %.4f | 大きさの比 %.3f'%(r.median(),r.mean(),float((h[nc_:].float()**2).sum(-1)[m].mean()/s[m].mean())),flush=True)
for l in range(NL):
  t0=time.time();g={x:W(f'blk.{l}.{x}.weight') for x in GN};g8=dict(g);g8.update({x:Q.W(f'blk.{l}.{x}.weight') for x in AT})
  for i in range(0,len(hs),BS):hs[i:i+BS]=attn(hs[i:i+BS].float(),g).to(bf);h8[i:i+BS]=attn(h8[i:i+BS].float(),g8).to(bf)
  fn,pn=g['ffn_norm'],g['post_ffw_norm'].clone();del g,g8
  w8=[Q.W(f'blk.{l}.ffn_{x}.weight') for x in('gate','up','down')]
  for i in range(0,n,BB):y=rms(H8[i:i+BB].float())*fn;o=lin(F.silu(lin(y,w8[0]))*lin(y,w8[1]),w8[2]);H8[i:i+BB]=(H8[i:i+BB].float()+rms(o,1e-8)*pn).to(bf)
  del w8,o;gw=K2(l,'gate');ow=[K2(l,'up'),K2(l,'down')];pn[JD]=0;z=sp.load(l);out=z['out'].clone();P,M,con=z['P'],z['M'].clone(),z['con'].clone()
  K=torch.empty((n,E),dtype=bf);Lp=torch.empty((n,RK+1))
  for i in range(0,n,BB):
    y=rms(HS[i:i+BB].float())*fn;g0=lin(y,gw);gg=F.silu(g0);a=gg*lin(y*z['xin'],z['u']);K[i:i+BB]=lin((a-z['mean'])*(g0>=z['gt']),z['dT']).to(bf);Lp[i:i+BB,:RK]=y@P.T;Lp[i:i+BB,RK]=1
    d=~mv[i:i+BB]
    if d.any():o=lin(gg[d]*lin(y[d],ow[0]),ow[1]);HS[i:i+BB][d]=(HS[i:i+BB][d].float()+rms(o,1e-8)*pn).to(bf)
  del ow,gw,a,g0,gg,z['u'],z['dT'];gc.collect()
  om=lambda i,j:(K[i:j].float()+Lp[i:j]@torch.cat((M,con[None])))*out
  if l<len(ST):
    c=ST[l];out,M,con,gam=c['out'],c['M'],c['con'],c['gam']
  else:
    gam=.9
    def scale(o):o=o.clone();o[:,JD]=0;return torch.rsqrt((o**2).mean(1)+1e-20)
    for it in range(3):
      A=torch.zeros(RK+1,RK+1);U=torch.zeros(RK+1,E);V=torch.zeros(RK+1,E);kk=torch.zeros(E);kt=torch.zeros(E);tt=0.
      for i in range(0,n,BB):
        m=fv[i:i+BB]
        if not m.any():continue
        w=scale(om(i,i+BB)[m])*gam;Z=Lp[i:i+BB][m]*w[:,None];k=K[i:i+BB][m].float()*out*w[:,None];t=(H8[i:i+BB][m].float()-HS[i:i+BB][m].float())/pn.clamp_min(1e-3);t[:,JD]=0
        A+=Z.T@Z;U+=Z.T@k;V+=Z.T@t;kk+=(k*k).sum(0);kt+=(k*t).sum(0)
      lam=A.diagonal()[:RK].mean()*.003;A+=torch.diag(torch.cat((torch.full((RK,),float(lam)),torch.zeros(1))));AU=torch.linalg.solve(A,U);AV=torch.linalg.solve(A,V)
      ge=((kt-(U*AV).sum(0))/(kk-(U*AU).sum(0)).clamp_min(1e-9)).clamp(.3,3);C=AV-AU*ge
      # o = (K + L M + con) * out。out' = out*ge、M' = C/out'
      out=out*ge;M=C[:RK]/out;con=C[RK]/out
      a1=a2=a3=0.
      for i in range(0,n,BB):
        m=fv[i:i+BB]
        if not m.any():continue
        o=om(i,i+BB)[m];o[:,JD]=0;x=o*scale(o)[:,None]*pn;t=H8[i:i+BB][m].float()-HS[i:i+BB][m].float();t[:,JD]=0;a1+=float((x*t).sum());a2+=float((x*x).sum());a3+=float((t*t).sum())
      gam=min(a1/a2,1.);print('  ',l,it,'倍率 %.3f 説明できる割合 %.3f ge中央値 %.3f'%(a1/a2,a1*a1/a2/a3,float(ge.median())),flush=True)
    ST.append(dict(out=out,M=M,con=con,gam=gam));torch.save(ST,OUTF)
  for i in range(0,n,BB):
    m=mv[i:i+BB]
    if m.any():o=om(i,i+BB)[m];o[:,JD]=0;HS[i:i+BB][m]=(HS[i:i+BB][m].float()+o*torch.rsqrt((o**2).mean(1,keepdim=True)+1e-20)*gam*pn).to(bf)
  show(l,'%.0f秒'%(time.time()-t0),hs);del K,Lp,z;gc.collect()
torch.save(hs[nc_:].clone(),'hc5.pt')
