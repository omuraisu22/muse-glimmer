# 選び直しで、どの成分の誤差が減り、どの成分の誤差が増えたか (41層目のゲートと up)
import os,sys,time;os.chdir('/home/claude/sp');sys.path[:0]=['.','/home/claude/why']
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
from lib8 import L8,q8w
from q8mod import run8 as Q
src=open('/home/claude/why/late4.py').read();ns={}
E=6656;BS=3;l=41;AT=('attn_q','attn_k','attn_v','attn_gate','attn_output');NN=('attn_norm','attn_q_norm','attn_k_norm','post_attention_norm','ffn_norm','post_ffw_norm')
i0=src.index('def heads');i1=src.index('for l in range(l0,52)');exec(src[i0:i1])
def dqn(nm,q):d,t,o=T[nm];return deq(bytearray(q.tobytes()),int(np.prod(d)),t,(d[1],d[0]))
fl=lambda h,i:h[i:i+BS].float()
hc=torch.load('cl.pt')[1][::2].clone();ht=torch.load('h41.pt').to(bf);n_=lambda x:f'blk.{l}.{x}.weight';g={x:W(n_(x)) for x in NN};an,pa,fn=g['attn_norm'],g['post_attention_norm'],g['ffn_norm']
J=torch.stack([(rms(fl(h,i))*an).abs().amax((0,1)) for h in(hc,ht) for i in range(0,len(h),BS)]).amax(0).topk(16)[1];w={x:L8(W(n_(x)),None if x=='attn_output' else J,x=='attn_output') for x in AT}
def run(h):
  o=[]
  for i in range(0,len(h),BS):x=fl(h,i);o.append(((rms(x+heads(rms(x)*an,g,w)*pa))*fn)[:,4:].reshape(-1,E))
  return torch.cat(o)
yc,yt=run(hc),run(ht);t0=time.time();H=yc.T@yc/len(yc);ev,V=torch.linalg.eigh(H);V=V.flip(1);ev=ev.flip(0);print('固有値分解 %.0f秒'%(time.time()-t0),'エネルギーの割合: 1-16 %.3f 17-128 %.3f 129-512 %.3f 513-2048 %.3f 2049- %.3f'%tuple(float(ev[a:b].sum()/ev.sum()) for a,b in((0,16),(16,128),(128,512),(512,2048),(2048,E))))
lt=((yt@V)**2).mean(0);GR=((0,1),(1,16),(16,128),(128,512),(512,2048),(2048,E))
for x in('gate','up'):
  nm=n_('ffn_'+x);w8=q8w(Q,deq,nm).float();a=W(nm).float();b=dqn(nm,np.fromfile('/home/claude/gq/new/'+nm,np.uint8)).float()
  S=(w8@V)**2;s=S.sum(0)*lt;ea=(((a-w8)@V)**2).sum(0)*lt;eb=(((b-w8)@V)**2).sum(0)*lt;del S
  print(x,'全体の誤差 %.4f→%.4f'%(ea.sum()/s.sum(),eb.sum()/s.sum()))
  for i,j in GR:print('   成分 %d-%d: 信号の割合 %.3f  その成分での誤差 %.3f→%.3f (%+.0f%%)  誤差全体に占める割合 %.2f→%.2f'%(i+1,j,s[i:j].sum()/s.sum(),ea[i:j].sum()/s[i:j].sum(),eb[i:j].sum()/s[i:j].sum(),100*(eb[i:j].sum()/ea[i:j].sum()-1),ea[i:j].sum()/ea.sum(),eb[i:j].sum()/eb.sum()))
  # 重みそのものの誤差 (入力の大きさで重みづけしない) と、大きさ
  print('   重みそのものの誤差 %.4f→%.4f  重みの長さ %.4f→%.4f'%(float(((a-w8)**2).sum()/(w8**2).sum()),float(((b-w8)**2).sum()/(w8**2).sum()),float((a**2).sum()/(w8**2).sum())**.5,float((b**2).sum()/(w8**2).sum())**.5))
  y=yt[::3];o8=y@w8.T;oa=y@a.T;ob=y@b.T;m=o8.mean(0);print('   出力: 大きさ %.3f→%.3f  文によって変わる分だけの誤差 %.4f→%.4f'%(float((oa*o8).sum()/(o8**2).sum()),float((ob*o8).sum()/(o8**2).sum()),float((((oa-oa.mean(0))-(o8-m))**2).sum()/((o8-m)**2).sum()),float((((ob-ob.mean(0))-(o8-m))**2).sum()/((o8-m)**2).sum())))
  del w8,a,b
