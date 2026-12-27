import torch,numpy as np
# 自作4bit: 行ごとに倍率1つ。列ごとの倍率 s は別に持つ
def q_rows(X,bits=4,w=None,iters=10):
  hi=2**(bits-1)-1;lo=-hi-1;mx=X.abs().amax(1,keepdim=True)+1e-12;best=None
  for f in np.linspace(.45,1.05,iters):
    t=mx*f/hi;q=(X/t).round().clamp_(lo,hi)
    t=((X*q*(1 if w is None else w)).sum(1,keepdim=True)/((q*q*(1 if w is None else w)).sum(1,keepdim=True)+1e-12))
    e=(((X-t*q)**2)*(1 if w is None else w)).sum(1,keepdim=True)
    if best is None:best=[e,t,q]
    else:
      m=e<best[0];best=[torch.where(m,e,best[0]),torch.where(m,t,best[1]),torch.where(m,q,best[2])]
  return best[1],best[2]
