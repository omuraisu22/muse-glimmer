import ctypes,torch,numpy as np
E=ctypes.CDLL('./emu4.so');P=lambda t:ctypes.c_void_p(t.data_ptr());LEV=torch.from_numpy(np.load('/home/claude/tcq2/L16.npy')).float().contiguous()
torch.manual_seed(0);R=512;W=torch.randn(R,256);I=torch.eye(256);D=torch.ones(256);F=torch.zeros(R,256)
def enc(W,wt):
    s=torch.zeros(R);o=torch.empty(R,256,dtype=torch.uint8);e=torch.empty(R,256);E.enc4_rows(P(W),P(F),R,P(I),P(D),P(LEV),P(s),P(o),P(e),P(wt),2);return e
e0=(enc(W,torch.ones(R))**2).mean(1);print('重さなし 誤差 %.4f'%e0.mean())
for sg in (.5,1,1.5,2):
    w=torch.exp(torch.randn(R)*sg)
    a=(enc(W,w)**2).mean(1)
    # 重い行と軽い行を交互に
    p=torch.empty(R,dtype=torch.long)
    for b in range(0,R,256):
        i=torch.argsort(w[b:b+256],descending=True)+b;p[b:b+256][0::2]=i[:128];p[b:b+256][1::2]=i[128:].flip(0)
    c=(enc(W[p],w[p].contiguous())**2).mean(1)
    q=torch.sort(w,descending=True)[1]; d=(enc(W[q],w[q].contiguous())**2).mean(1)
    print('ばらつき',sg,'重みつき誤差の比: そのまま %.3f 交互 %.3f 並べ替え順 %.3f | 理想 %.3f'%((a*w).sum()/(e0.mean()*w.sum()),(c*w[p]).sum()/(e0.mean()*w.sum()),(d*w[q]).sum()/(e0.mean()*w.sum()),w.log().mean().exp()/w.mean()))
