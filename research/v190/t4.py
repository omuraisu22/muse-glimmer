from q4 import *
l=int(sys.argv[1]);J=torch.load(D+f'y-{l}.pt');y=J['y'].float();pn=J['pn'].float();tr,te=y[:4096],y[4096:];Y=(tr**2).mean(0);enc=rmk.Enc()
W8={x:load8(l,x).to(BF) for x in FF};W={x:rmk.reopen(enc,D+f'v170-{l}-{x[4:]}.pt').to(BF) for x in FF}
Dn=W['ffn_down'];D8=W8['ffn_down'];d1,dw=((x.float()*pn[:,None]).norm(dim=0) for x in(Dn,D8));dot=(Dn.float()*D8.float()*pn[:,None]**2).sum(0)
ej=0.;H2=0.
for v in tr.split(1024):
    h,h8=mid(v,W),mid(v,W8);o=lin(h8,D8);ej=ej+(((h*d1)**2-2*h*h8*dot+(h8*dw)**2)/(o**2).mean(-1,keepdim=True)).sum(0);H2=H2+(h8**2).sum(0)/len(tr)
od=ej.argsort(descending=True);print(l,'層 部品の誤差の割合 上位',{k:round(float(ej[od[:k]].sum()/ej.sum()),3) for k in(64,256,512,1024,2048,4096)},flush=True)
T=[(v,lin(mid(v,W8),D8)) for v in te.split(1024)];R=[rms(o,1e-8)*pn for _,o in T];den=sum(float((r**2).sum()) for r in R);H=[mid(v,W) for v,_ in T]
err=lambda O:100*sum(float(((rms(o,1e-8)*pn-r)**2).sum()) for o,r in zip(O,R))/den
print('今',round(err([lin(h,Dn) for h in H]),3),flush=True)
def near2(v,b,wt=None): return near(v,b,wt)
def nat(w,b,k=32,ch=None):  # 行 w (F×6656)
    if b>=8: return w
    sc=ch;s=sc.sqrt()*Y.clamp_min(1e-9)**-.25;z=sc**2*Y;o=z.argsort(descending=True)[:k];v=w/s;v[:,o]=0;q=near(v,b)*s;q[:,o]=w[:,o];return q
def dn(w,b,k=32):  # 出口 (6656×F)
    if b>=8: return w
    sc=(w**2).mean(1).sqrt();s=(sc/pn.abs().clamp_min(1e-6)).sqrt();E2=(w*w)@H2[fx]*pn**2;o=E2.argsort(descending=True)[:k];v=(w/s[:,None]).T.contiguous();v[:,o]=0;r=(near(v,b)*s).T.contiguous();r[o]=w[o];return r
cg,cu=((W8[x].float()**2).mean(0).sqrt() for x in('ffn_gate','ffn_up'))
for F_ in (640,1024,1280,1664,2048):
    fx=od[:F_].sort()[0];g,u,d=W8['ffn_gate'][fx].float(),W8['ffn_up'][fx].float(),D8[:,fx].float();H0=[h.index_fill(1,fx,0.) for h in H];B=[lin(h,Dn) for h in H0];r=[]
    for b in (3,4,5,8):
        g4,u4,d4=nat(g,b,ch=cg),nat(u,b,ch=cu),dn(d,b);r.append(f'{b}bit ({F_*6656*3*b/8e6:.1f}MB) {err([p+lin(F.silu(lin(v,g4))*lin(v,u4),d4) for (v,_),p in zip(T,B)]):.3f}%')
    print(F_,'個: ','  '.join(r),flush=True)
