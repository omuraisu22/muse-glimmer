# 41〜51層のFFN(ゲート・up)を、同じ大きさのまま選び直して、賢さがどう変わるかを見る
import sys;sys.argv=['x']
exec(open('/home/claude/gq/t1.py').read().split("if __name__=='__main__':")[0])
GN=('attn_norm','attn_q','attn_k','attn_v','attn_q_norm','attn_k_norm','attn_gate','attn_output','post_attention_norm','ffn_norm','post_ffw_norm')
LAM,ALP,SW=.05,.05,4;OUT='/home/claude/gq/new';os.makedirs(OUT,exist_ok=True)
hc=torch.load('cl.pt')[1].float();he=torch.load('h41.pt').float();ok=torch.ones(hc.shape[:2],dtype=torch.bool);ok[:,:4]=False;ok=ok.view(-1)
def dqn(nm,q):d,t,o=T[nm];return deq(bytearray(q.tobytes()),int(np.prod(d)),t,(d[1],d[0]))
for l in range(41,52):
  t0=time.time();g={n:W(f'blk.{l}.{n}.weight') for n in GN};he=attn(he,g)
  for i in range(0,len(hc),8):hc[i:i+8]=attn(hc[i:i+8],g)
  fn=g['ffn_norm'];Hs=torch.zeros(E,E);n=0
  for i in range(0,len(hc),8):y=(rms(hc[i:i+8])*fn).view(-1,E)[ok[i*Tn:(i+8)*Tn]];Hs+=y.T@y;n+=len(y)
  Hs/=n;dg=Hs.diagonal().clone();Hs*=1-ALP;Hs[range(E),range(E)]=dg*1.0+LAM*dg.mean();HP=pack(Hs);del Hs;ye=(rms(he)*fn).view(-1,E)
  for x in('gate','up','down'):
    nm=f'blk.{l}.ffn_{x}.weight';ty=TY[T[nm][1]][0]
    if x=='down' or ty!='iq2_xxs':g['ffn_'+x]=W(nm);print('  ',nm,ty,'そのまま');continue
    f=f'{OUT}/{nm}';t=time.time();w8=Q.W(nm);ref=lin(ye[::3],w8);er=lambda q:float(((lin(ye[::3],dqn(nm,q))-ref)**2).mean()/(ref**2).mean())
    if os.path.exists(f):q=np.fromfile(f,np.uint8);print('  ',nm,'保存済み')
    else:
      q,_=raw(nm);e0=er(q);wf=al(NF,E);torch.from_numpy(wf)[:]=w8.float();st=tune(wf,HP,q,NF,SW);del wf;q.tofile(f+'.t');os.replace(f+'.t',f);print('  ',nm,'%.0f秒'%(time.time()-t),[round(a/st[0],3) for a in st],'別の文章での誤差 %.4f → %.4f'%(e0,er(q)),flush=True)
    g['ffn_'+x]=dqn(nm,q);del w8,ref
  del HP;he=ffn(he,g)
  for i in range(0,len(hc),8):hc[i:i+8]=ffn(hc[i:i+8],g)
  del g;print(l,'%.0f秒'%(time.time()-t0),flush=True)
h=he;torch.save(h.to(bf),'/home/claude/gq/he.pt');on=W('output_norm.weight')
for i in range(len(h)):h[i]=rms(h[i])*on
O=Q.W('output.weight');R=np.zeros((nq,3))
for s in range(nq):
  p=S[s]['p'];tg=torch.tensor(S[s]['ids'][p:]);b=F.log_softmax(torch.load(f'ref_seqq.json_{s}.pt').float(),-1)
  q=F.log_softmax(20*torch.tanh(lin(h[s,p-1:Tn-1],O)*0.1961161345243454/20),-1);R[s]=[float((b.exp()*(b-q)).sum(-1).mean()),float((q.argmax(-1)==b.argmax(-1)).float().mean()),float(-q.gather(1,tg[:,None]).mean())]
print('選び直し KLD 日%.4f 英%.4f | 一致 日%.1f 英%.1f | NLL 日%.3f 英%.3f'%(R[:6,0].mean(),R[6:,0].mean(),100*R[:6,1].mean(),100*R[6:,1].mean(),R[:6,2].mean(),R[6:,2].mean()))
