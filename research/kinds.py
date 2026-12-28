# 圧縮の形式ごとの誤差くらべ: 本物の入力を通したときの、出力の誤差 (元の重みの出力に対する割合)
import os,sys,time;os.chdir('/home/claude/sp');sys.path[:0]=['.','/home/claude/why']
exec(open('prel.py').read().replace('seqc.json','seqc2.json'))
import gc,json
from lib8 import L8,q8w
from q8mod import run8 as Q
E=6656;LA=11;N=18;OUT='/home/claude/why/';AT=('attn_q','attn_k','attn_v','attn_gate','attn_output');NN=('attn_norm','attn_q_norm','attn_k_norm','post_attention_norm','ffn_norm','post_ffw_norm')
XF=np.memmap(OUT+'resp_x.dat',np.int16,'r',shape=(53-LA,N,Tn,E));KD={'iq1_s':19,'iq1_m':29,'iq2_xxs':16,'iq2_xs':17,'q2_K':10,'iq2_s':22,'iq3_xxs':18,'iq3_s':21,'q3_K':11,'iq4_xs':23,'q4_K':12}
B_.ggml_quantize_init.argtypes=[ctypes.c_int];B_.ggml_quantize_chunk.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_void_p];B_.ggml_quantize_chunk.restype=ctypes.c_size_t
for k in KD.values():B_.ggml_quantize_init(k)
def quant(w,k,im):  # 行を分けて2つのコアで
  R,C=w.shape;nm,bs,by=TY[KD[k]];rb=C//bs*by;b=np.empty(R*rb,np.uint8);w=w.contiguous();im=im.contiguous()
  f=lambda a:B_.ggml_quantize_chunk(KD[k],w.data_ptr()+a[0]*C*4,b.ctypes.data+a[0]*rb,0,a[1]-a[0],C,im.data_ptr())
  with ThreadPoolExecutor(2) as x:list(x.map(f,[(0,R//2),(R//2,R)]))
  return deq(bytearray(b.tobytes()),R*C,KD[k],(R,C)).float(),rb*8/C
LY=[int(x) for x in os.environ.get('LY','14,24,34,44,50').split(',')];NR=int(os.environ.get('NR','256'));RES={}
for l in LY:
  t0=time.time();n_=lambda x:f'blk.{l}.{x}.weight';g={x:W(n_(x)) for x in NN};x=torch.from_numpy(np.array(XF[l-LA,::2])).view(bf).float();Bn=len(x);w={k:W(n_(k)).float() for k in AT};X=(rms(x)*g['attn_norm']).reshape(-1,E)
  q=(X@w['attn_q'].T).view(Bn,Tn,32,128).transpose(1,2);k=(X@w['attn_k'].T).view(Bn,Tn,2,128).transpose(1,2);v=(X@w['attn_v'].T).view(Bn,Tn,2,128).transpose(1,2)
  q=rope(rms(q)*g['attn_q_norm']);k=rope(rms(k)*g['attn_k_norm']);o=F.scaled_dot_product_attention(q,k.repeat_interleave(16,1),v.repeat_interleave(16,1),is_causal=True).transpose(1,2).reshape(-1,4096)*torch.sigmoid(X@w['attn_gate'].T)
  y=(rms(x+(rms(o@w['attn_output'].T,1e-8)*g['post_attention_norm']).view(Bn,Tn,E))*g['ffn_norm']).reshape(-1,E);del w
  gw,uw=q8w(Q,deq,n_('ffn_gate')).float(),q8w(Q,deq,n_('ffn_up')).float();a=F.silu(y@gw.T)*(y@uw.T);rg=np.random.default_rng(0);keepr=lambda R:torch.from_numpy(np.sort(rg.choice(R,min(NR,R),False)))
  for nm,inp,w8 in(('ffn_gate',y,gw),('ffn_up',y,uw),('ffn_down',a,None),('attn_gate',X,None),('attn_output',o,None)):
    w8=q8w(Q,deq,n_(nm)).float() if w8 is None else w8;w8=w8[keepr(len(w8))].clone();cut=len(inp)*2//3;im=(inp[:cut]**2).mean(0);te=inp[cut:];T0=te@w8.T;s0=(T0**2).sum();r={}
    r['いまの重み']=round(float(((te@(W(n_(nm)).float()[keepr(1)*0+0] if False else torch.zeros(1,w8.shape[1])).T)**2).sum()/s0),4)
    for kd in KD:wq,bpw=quant(w8,kd,im);r[kd]=(round(bpw,2),round(float(((te@wq.T-T0)**2).sum()/s0),4))
    r.pop('いまの重み');RES[f'{l} {nm}']=r;z=r['iq2_xxs'][1];print(l,nm,T[n_(nm)][1],' '.join(f'{k}({v[0]}) {v[1]:.4f}[{v[1]/z:.2f}]' for k,v in r.items()),flush=True)
  del gw,uw,a;gc.collect();print(l,'%.0f秒'%(time.time()-t0),flush=True)
json.dump(RES,open(OUT+'kinds.json','w'),ensure_ascii=False)
