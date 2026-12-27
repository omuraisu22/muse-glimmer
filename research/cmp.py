import os,sys
os.environ['GG']=sys.argv[1]
from run import *
from concurrent.futures import ThreadPoolExecutor
seqf,out=sys.argv[2],sys.argv[3]
S=json.load(open(seqf));Tn=448;ns=len(S)
B_=ctypes.CDLL('/home/claude/lc/bt/bin/libggml-base.so')
TY={29:('iq1_m',256,56),19:('iq1_s',256,50),3:('q4_1',32,20),8:('q8_0',32,34),143:('ptq1_0',128,28),18:('iq3_xxs',256,98),16:('iq2_xxs',256,66),10:('q2_K',256,84),11:('q3_K',256,110),12:('q4_K',256,144),13:('q5_K',256,176),14:('q6_K',256,210),21:('q3_K',256,110),2:('q4_0',32,18),23:('iq4_xs',256,136),17:('iq2_xs',256,74),22:('iq2_s',256,82)}
TY[21]=('iq3_s',256,110)
def deq(s,n,ty,shape):
  nm,bs,by=TY[ty];f=getattr(B_,'dequantize_row_'+nm);f.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64]
  r=torch.empty(shape,dtype=bf);R,K=shape if len(shape)==2 else (1,shape[0]);rb=K//bs*by;base=ctypes.addressof((ctypes.c_char*len(s)).from_buffer(s));r2=r.view(R,K)
  def part(a):
    st=max(1,min(256,R));buf=torch.empty((st,K))
    for i in range(a[0],a[1],st):
      k=min(st,a[1]-i);f(base+i*rb,buf.data_ptr(),k*K);r2[i:i+k]=buf[:k].to(bf)
  if R<4:part((0,R))
  else:
    with ThreadPoolExecutor(2) as x:list(x.map(part,[(0,R//2),(R//2,R)]))
  return r
def W(nm):
  d,t,o=T[nm];n=int(np.prod(d))
  if t==0:return torch.frombuffer(rd(B+o,n*4),dtype=torch.float32).clone()
  if t not in TY:raise SystemExit(f'型{t} {nm}')
  return deq(rd(B+o,n//TY[t][1]*TY[t][2]),n,t,(d[1],d[0]))
# アダマール回転
sg={};HW=set()
def meta():
  b=open(P,'rb').read(40<<20);p=[4];SZ={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
  def u(c):
    v=struct.unpack_from('<'+c,b,p[0])[0];p[0]+=struct.calcsize('<'+c);return v
  def val(t):
    if t==8:
      n=u('Q');s=b[p[0]:p[0]+n];p[0]+=n;return s
    if t==9:
      k=u('I');n=u('Q')
      if k in SZ:
        r=np.frombuffer(b,'<'+SZ[k],n,p[0]);p[0]+=r.nbytes;return r
      return [val(k) for _ in range(n)]
    return u(SZ[t])
  u('I');u('Q');nk=u('Q');M={}
  for _ in range(nk):k=val(8).decode();M[k]=val(u('I'))
  return M
M=meta()
if 'prism.hadamard.version' in M:
  o=0
  for w in M['prism.hadamard.sign_widths']:sg[int(w)]=torch.from_numpy(M['prism.hadamard.sign_values'][o:o+w].astype(np.float32));o+=w
  print('アダマール',M['prism.hadamard.block_size'],list(sg),flush=True)
def had(x):
  if not sg:return x
  K=x.shape[-1];y=(x*sg[K]).reshape(-1,512)
  h=1
  while h<512:
    y=y.view(-1,512//(2*h),2,h);y=torch.stack((y[:,:,0]+y[:,:,1],y[:,:,0]-y[:,:,1]),2).reshape(-1,512);h*=2
  return (y/512**.5).view(x.shape)
def attn(h,g):
  Bn,Tn,_=h.shape;x=rms(h)*g['attn_norm'];xr=had(x)
  q=lin(xr,g['attn_q']).view(Bn,Tn,32,128).transpose(1,2);k=lin(xr,g['attn_k']).view(Bn,Tn,2,128).transpose(1,2);v=lin(xr,g['attn_v']).view(Bn,Tn,2,128).transpose(1,2)
  q=rope(rms(q)*g['attn_q_norm']);k=rope(rms(k)*g['attn_k_norm']);k=k.repeat_interleave(16,1);v=v.repeat_interleave(16,1)
  o=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(Bn,Tn,4096)
  o=lin(had(o*torch.sigmoid(lin(xr,g['attn_gate']))),g['attn_output']);return h+rms(o,1e-8)*g['post_attention_norm']
def ffn(h,g):
  x=h.reshape(-1,6656);y=had(rms(x)*g['ffn_norm']);a=F.silu(lin(y,g['ffn_gate']))*lin(y,g['ffn_up']);return h+(rms(lin(had(a),g['ffn_down']),1e-8)*g['post_ffw_norm']).view(h.shape)
d,t,o=T['token_embd.weight'];ty=TY[t];r=d[0]//ty[1]*ty[2];idx=[int(i) for s in S for i in s['ids']]
h=torch.stack([deq(rd(B+o+i*r,r),d[0],t,(d[0],)) for i in idx]).float();h=rms(h).view(ns,Tn,-1);t0=time.time()
for l in range(52):
  g={n:W(f'blk.{l}.{n}.weight') for n in('attn_norm','attn_q','attn_k','attn_v','attn_q_norm','attn_k_norm','attn_gate','attn_output','post_attention_norm')}
  for i in range(0,ns,8):h[i:i+8]=attn(h[i:i+8],g)
  g={n:W(f'blk.{l}.{n}.weight') for n in('ffn_norm','ffn_gate','ffn_up','ffn_down','post_ffw_norm')}
  for i in range(0,ns,8):h[i:i+8]=ffn(h[i:i+8],g)
  del g
  if l%13==0:print(l,'%.0f秒'%(time.time()-t0),float((h**2).mean()),flush=True)
h=rms(h)*W('output_norm.weight');O=W('output.weight');res=[]
for s in range(ns):
  p=S[s]['p'];tg=torch.tensor(S[s]['ids'][p:]);q=F.log_softmax(20*torch.tanh(lin(h[s,p-1:Tn-1],O)*0.1961161345243454/20),-1)
  a=[float(-q.gather(1,tg[:,None]).mean())]
  f=f'ref_{seqf}_{s}.pt'
  if out=='ref':torch.save(q.half(),f)
  else:
    b=torch.load(f).float();b=F.log_softmax(b,-1);a+=[float((b.exp()*(b-q)).sum(-1).mean()),float((b.argmax(-1)==q.argmax(-1)).float().mean())]
  res.append(a)
json.dump(res,open(f'res_{out}.json','w'))
for s,a in zip(S,res):print(s['id'],np.round(a,4).tolist())
R=np.array(res)
for nm,a,b in(('会話・日',0,9),('会話・英コード',9,12),('文章・日',12,15),('文章・英',15,19)):print(out,nm,R[a:b].mean(0).round(4).tolist())
