exec(open('t_lab.py').read().split("e=E2();C=1024")[0])
import sys
H,te=torch.load('/home/claude/tcq/h41ffn.pt');print(H.shape,te.shape,'列の大きさ 最大/中央',float((H.diagonal().max()/H.diagonal().median())),flush=True)
e=E2();T8=Gguf(Q8);C=6656;R=1024;g=torch.Generator().manual_seed(0)
si=(torch.randint(0,2,(C,),generator=g).float()*2-1);so=(torch.randint(0,2,(R,),generator=g).float()*2-1)
HG=gm.power(H.clone(),.5).flip(0,1).contiguous();F_={}
for ri in (0,1):
    h=HG.clone()
    if ri:gl.rot_h(h,si)
    F_[ri]=gm.Fac([h])
for x in ('ffn_gate','ffn_up'):
    w=T8.rows(f'blk.41.{x}.weight',range(4096,4096+R)).view(R,C).float();r0=te@w.T;err=lambda q:float((((q-w)@te.T)**2).sum()/(r0**2).sum())
    for rate in (2,1.5):
        for nm,ri,ro in (('なし',0,0),('入力',1,0),('両方',1,1)):
            t0=time.time();q=w.clone()
            if ri:q=gl.had(q*si,1)
            if ro:q=gl.had(q*so[:,None],0)
            q=e.quant(rate,q,F_[ri])
            if ro:q=gl.had(q,0)*so[:,None]
            if ri:q=gl.had(q,1)*si
            print(x,rate,nm,'出力の誤差 %.4f 重みの誤差 %.4f %.0f秒'%(err(q),float(((q-w)**2).sum()/(w**2).sum()),time.time()-t0),flush=True)
