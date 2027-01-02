# 見渡し (1bit) を、注意を足す前の入力で先にすませておけるか。残す部品を、どれだけ見つけられるか
import sys,time
sys.argv=['x','2']
exec(open('mixest.py').read().split('def flow')[0])
z=np.load(DATA);T8=Gguf(Q8);sp=Sparse(SPARSE);Dd=Docs(z,'cal',pick=np.arange(0,123,4));uni=np.unique(Dd.ids);tab=table([(T8,i) for i in uni],uni);S=Dd.embed(tab);del tab;print('語',int(Dd.n.sum()),flush=True)
for l in range(13):
    t0=time.time();g=norms(T8,l);w={x:T8.w(nm(l,x)).to(BF) for x in AT};S0=[v.clone() for v in S]
    for k in range(len(S)):S[k]=att(S[k].float(),g,w).to(BF)
    del w;G8=T8.w(nm(l,'ffn_gate')).float()
    if l<11:
        s=sp.load(l);gt,sc=s['gt'],s['sc'];del s;gk=K2(l,'gate');mu=G8.mean(0);cr=(G8-mu).pow(2).mean(0).sqrt();Yw=torch.cat([(rms(S[k].float())*g['ffn_norm'])[Dd.use(k)] for k in range(0,len(S),3)]);wt=(Yw**2).mean(0)*cr**2;ts=torch.empty(NF);sg=torch.empty((NF,E),dtype=BF)
        for i in range(0,NF,2048):q=(G8[i:i+2048]-mu)/cr;ts[i:i+2048]=(q.abs()*wt).sum(1)/wt.sum();sg[i:i+2048]=((q>=0).float()*2-1).to(BF)
        est=lambda y:(y@mu)[:,None]+lin(y*cr,sg)*ts;st=None;R=[]
        for k in range(0,len(S),3):  # ずれ (本当に大きいときの平均) を直してから比べる
            m=Dd.use(k);y=(rms(S[k].float())*g['ffn_norm'])[m];y0=(rms(S0[k].float())*g['ffn_norm'])[m];v=lin(y,gk);on=v>=gt;e,e0=est(y),est(y0);R.append((on,((F.silu(v)*sc)**2*on),e.to(BF),e0.to(BF),(y*y0).sum(1)/y.norm(dim=1)/y0.norm(dim=1)))
        n1=sum(r[0].sum(0) for r in R).float()+5;res=[]
        for j in (2,3):
            b=sum(((r[j].float()-gt)*r[0]).sum(0) for r in R)/n1  # しきい値からの平均の差
            b=sum((torch.where(r[0],r[j].float()-gt,0.)).sum(0) for r in R)/n1
            for mg in (0.,):
                # 余裕を変えて、候補の割合と、見つけた分 (数・強さ)
                for q in (.04,.08,.12,.2):
                    d=torch.cat([(r[j].float()-gt-0*b).flatten()[::37] for r in R]);th=d.kthvalue(int(len(d)*(1-q)))[0];hit=sum(float(((r[j].float()-gt>=th)&r[0]).sum()) for r in R);al=sum(float(r[0].sum()) for r in R);he=sum(float((r[1]*(r[j].float()-gt>=th)).sum()) for r in R);ae=sum(float(r[1].sum()) for r in R);res.append((q,round(hit/al,3),round(he/ae,4)))
        print(l,'残す %.3f'%(al/sum(r[0].numel() for r in R)),'入力の向きの近さ %.3f'%torch.cat([r[4] for r in R]).mean(),'今の入力で',res[:4],'前の入力で',res[4:],'%.0f秒'%(time.time()-t0),flush=True);del sg,gk,R,Yw
    w={'ffn_gate':G8.to(BF),**{x:T8.w(nm(l,x)).to(BF) for x in('ffn_up','ffn_down')}};del G8
    for k in range(len(S)):S[k]=ffn(S[k].float(),g,w).to(BF)
    del w
