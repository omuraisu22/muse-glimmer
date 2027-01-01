# 重み1枚ごとの効き方から、bit の配り方を決める
import json,sys,numpy as np
J=json.load(open('/mnt/user-data/uploads/C:--MuseWorkspace/loop/old-tools/sens-v130.json'));ja=np.array(J['ja']);TY=json.load(open('types.json'))
K=('ffn_gate','ffn_up','ffn_down','attn_q','attn_k','attn_v','attn_gate','attn_output')
N=dict(ffn_gate=6656*19968,ffn_up=6656*19968,ffn_down=6656*19968,attn_q=6656*4096,attn_gate=6656*4096,attn_output=6656*4096,attn_k=6656*256,attn_v=6656*256)
BY={10:84,11:110,12:144,16:66,17:74,18:98,19:50,21:110,22:82,23:136,29:56}
D0={10:.080,11:.033,16:.118,17:.090,18:.033,19:.23,21:.024,22:.062,23:.0095,29:.20}  # 正規分布のときの誤差 (おおよそ)
NEW={1.5625:.1415,2.0625:.0740,3.125:.0205,3.625:.0105,4.125:.0055}
def cur(l,t):
    y=TY[l][K.index(t)];return BY[y]*8/256,(.075 if t[0]=='f' and y==16 else D0[y])
it=[];M=[]
for l in range(52):
    for t in K:
        v=np.array(J['W'][f'blk.{l}.{t}.weight']);b,d=cur(l,t);it.append((l,t,N[t],b,d));M.append(v)
M=np.array(M)  # 重み × 文章
# 外れた文章の影響をおさえる: 文章ごとの合計でならしてから平均する
tot=M.sum(0);S=np.stack([(M[:,ja]/tot[ja]).mean(1),(M[:,~ja]/tot[~ja]).mean(1)],1)  # それぞれ合計 1
if __name__=='__main__':
    print('合計の確認',S.sum(0))
    g=lambda l:0 if l<11 else 1 if l<20 else 2 if l<31 else 3 if l<42 else 4
    for name,f in (('FFN',lambda t:t[0]=='f'),('注意',lambda t:t[0]=='a')):
        a=np.zeros((5,2))
        for (l,t,*_),s in zip(it,S):
            if f(t):a[g(l)]+=s
        print(name,'層 0-10 / 11-19 / 20-30 / 31-41 / 42-51  日本語',np.round(a[:,0]*100,1),'英語・コード',np.round(a[:,1]*100,1))
    cpu=int(sys.argv[1]) if len(sys.argv)>1 else 4;rho=float(sys.argv[2]) if len(sys.argv)>2 else .85
    now=sum(n*b/8 for l,t,n,b,d in it if not(t[0]=='f' and l<11))/1e6;print('今の GPU の重み %.0fMB (CPU 11層)'%now)
    def solve(w,B,cpu,rho):  # w: (日本語, 英語) の重み。B: GPU に置ける MB
        def pick(lam):
            out=[]
            for (l,t,n,b,d),s in zip(it,S):
                if t[0]=='f' and l<cpu:out.append((None,0,s*1.0));continue  # CPU の層は今のまま
                c=[(r,n*r/8e6,s*(D*rho/d)) for r,D in NEW.items()]
                out.append(min(c,key=lambda q:q[2]@w+lam*q[1]))
            return out
        lo,hi=1e-9,1
        for _ in range(60):
            m=(lo*hi)**.5;o=pick(m)
            if sum(q[1] for q in o)>B:lo=m
            else:hi=m
        return pick(hi)
    for nm,w in (('日本語と英語を同じ重さ',(.5,.5)),('英語だけ',(0,1)),('日本語だけ',(1,0))):
        o=solve(np.array(w),now,cpu,rho);k=sum(q[2] for q in o);mb=sum(q[1] for q in o)
        print(f'{nm}: CPU {cpu}層 GPU {mb:.0f}MB → ずれ (今を1として) 日本語 {k[0]:.3f} 英語・コード {k[1]:.3f}')
        for gg in range(5):
            r={}
            for (l,t,n,*_),q in zip(it,o):
                if g(l)==gg and q[0]:r.setdefault(t,[]).append(q[0])
            print('   ',['0-10','11-19','20-30','31-41','42-51'][gg],{t.replace('attn','a').replace('ffn','f'):round(float(np.mean(v)),2) for t,v in r.items()})
