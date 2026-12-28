# AMX のない機械でも速く層を流すための int8 (VNNI) の掛け算
import torch
_z={}
def _zp(n):
  if n not in _z:_z[n]=torch.zeros(n,dtype=torch.int64)
  return _z[n]
class L8:
  def __init__(s,w,J=None,two=False,bb=1344):
    R,C=w.shape;s.two=two;s.J=J;s.wj=w[:,J].float().clone() if J is not None else None
    s.ws=torch.empty(R);q=torch.empty((R,C),dtype=torch.int8)
    for i in range(0,R,1024):
      t=w[i:i+1024].float()
      if t.data_ptr()==w[i:i+1024].data_ptr():t=t.clone()
      if J is not None:t[:,J]=0
      a=t.abs().amax(1).clamp_min(1e-20)/127;s.ws[i:i+1024]=a;q[i:i+1024]=(t/a[:,None]).round_().to(torch.int8)
    s.z=_zp(R);s.P=torch.ops.onednn.qlinear_prepack(q,[bb,C])
  def _m(s,q):return torch.ops.onednn.qlinear_pointwise(q.add_(128).to(torch.uint8),1.0,128,s.P,s.ws,s.z,None,1.0,0,torch.float32,"none",[],"")
  def __call__(s,x):
    x=x.float();xj=None
    if s.J is not None:xj=x[:,s.J].clone();x=x.clone();x[:,s.J]=0
    sc=x.abs().amax(1,keepdim=True).clamp_min(1e-20)/127;q=(x/sc).round_()
    if s.two:
      r=x-q*sc;s2=sc/254;y=s._m(q).mul_(sc);y+=s._m((r/s2).round_().clamp_(-127,127)).mul_(s2)
    else:y=s._m(q).mul_(sc)
    if xj is not None:y+=xj@s.wj.T
    return y
def q8w(Q,deq,nm):  # Q8_0 を AMX なしの機械でも読む
  import numpy as np
  d,t,o=Q.T[nm];n=int(np.prod(d));return deq(Q.rd(Q.B+o,n//32*34),n,8,(d[1],d[0]))
def mk(R,C,fn,J=None,two=False):  # fn(i,j) が i〜j行の float を返す
  o=L8.__new__(L8);o.two=two;o.J=J;o.wj=torch.empty((R,len(J))) if J is not None else None;o.ws=torch.empty(R);q=torch.empty((R,C),dtype=torch.int8)
  for i in range(0,R,1024):
    j=min(R,i+1024);t=fn(i,j)
    if J is not None:o.wj[i:j]=t[:,J];t[:,J]=0
    a=t.abs().amax(1).clamp_min(1e-20)/127;o.ws[i:j]=a;q[i:j]=(t/a[:,None]).round_().to(torch.int8)
  o.z=_zp(R);o.P=torch.ops.onednn.qlinear_prepack(q,[1344,C]);return o
