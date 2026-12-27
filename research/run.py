import torch,numpy as np,ctypes,sys,json,time,struct,os,urllib.request
import torch.nn.functional as F
sys.path.insert(0,'/home/claude')
torch.set_num_threads(2);torch.set_grad_enabled(False)
P=os.environ.get('GG','/home/claude/dl/q8.gguf');L=ctypes.CDLL('./q8.so')
def header():
  b=open(P,'rb').read(40<<20);p=[4];SZ={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
  def u(c):
    v=struct.unpack_from('<'+c,b,p[0])[0];p[0]+=struct.calcsize('<'+c);return v
  def skip(t):
    if t==8:n=u('Q');p[0]+=n
    elif t==9:
      k=u('I');n=u('Q')
      if k in SZ:p[0]+=SZ[k]*n
      else:
        for _ in range(n):skip(k)
    else:p[0]+=SZ[t]
  u('I');nt=u('Q');nk=u('Q')
  for _ in range(nk):skip(8);skip(u('I'))
  T={}
  for _ in range(nt):
    n=u('Q');nm=b[p[0]:p[0]+n].decode();p[0]+=n;d=[u('Q') for _ in range(u('I'))];T[nm]=(d,u('I'),u('Q'))
  return T,(p[0]+31)//32*32
T,B=header();fd=os.open(P,os.O_RDONLY)
def rd(o,n):
  b=bytearray(n);m=memoryview(b);g=0
  while g<n:
    k=os.preadv(fd,[m[g:g+(64<<20)]],o+g)
    if k<=0:raise EOFError
    g+=k
  return b
def ready(nm):
  d,t,o=T[nm];return B+o+int(np.prod(d))//32*34
def W(nm):
  d,t,o=T[nm];n=int(np.prod(d))
  if t==0:return torch.frombuffer(rd(B+o,n*4),dtype=torch.float32).clone()
  s=rd(B+o,n//32*34);r=torch.empty((d[1],d[0]),dtype=torch.bfloat16)
  L.q8bf((ctypes.c_char*len(s)).from_buffer(s),ctypes.c_void_p(r.data_ptr()),ctypes.c_size_t(n//32));return r
def wait(nm):
  while os.path.getsize(P)<ready(nm):time.sleep(5)
def rms(x,e=1e-5):return x*torch.rsqrt((x.float()**2).mean(-1,keepdim=True)+e)
bf=torch.bfloat16
def lin(x,w):return F.linear(x.to(bf),w).float()
def rope(x):  # B,H,T,D 交互配置
  D=x.shape[-1];t=torch.arange(x.shape[2]).float()[:,None];f=500000.0**(-torch.arange(0,D,2).float()/D);c,s=torch.cos(t*f),torch.sin(t*f)
  a,b=x[...,0::2],x[...,1::2];return torch.stack((a*c-b*s,a*s+b*c),-1).flatten(-2)
def attn(h,l,A):
  def g(n):
    if n not in A:A[n]=W(f'blk.{l}.{n}.weight')
    return A[n]
  Bn,Tn,_=h.shape;x=rms(h)*g('attn_norm')
  q=lin(x,g('attn_q')).view(Bn,Tn,32,128).transpose(1,2);k=lin(x,g('attn_k')).view(Bn,Tn,2,128).transpose(1,2);v=lin(x,g('attn_v')).view(Bn,Tn,2,128).transpose(1,2)
  q=rope(rms(q)*g('attn_q_norm'));k=rope(rms(k)*g('attn_k_norm'))
  k=k.repeat_interleave(16,1);v=v.repeat_interleave(16,1)
  o=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(Bn,Tn,4096)
  o=o*torch.sigmoid(lin(x,g('attn_gate')));o=lin(o,g('attn_output'))
  return h+rms(o,1e-8)*g('post_attention_norm')
def embed(ids):
  d,t,o=T['token_embd.weight'];r=d[0]//32*34;h=torch.empty(len(ids),d[0],dtype=bf)
  for i,x in enumerate(ids):
    s=rd(B+o+int(x)*r,r);L.q8bf((ctypes.c_char*len(s)).from_buffer(s),ctypes.c_void_p(h[i].data_ptr()),ctypes.c_size_t(d[0]//32))
  return h.float()
