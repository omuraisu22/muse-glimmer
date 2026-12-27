# cal5.pt (見積もりの作り直し) を、DLL が読む <補助ファイル>.fix にする
import torch,struct,sys,numpy as np
C=torch.load('cal5.pt',weights_only=False);E=6656;F=19968;R=512;JD=2240
f=open(sys.argv[1],'wb');f.write(struct.pack('<8s4I',b'MUSEFIX1',len(C),E,F,R));Qd=[]
for l,c in enumerate(C):
  out=c['out'].clone();out[JD]=0;M=c['M'];s=M.abs().amax(1).clamp_min(1e-12)/127;q=(M/s[:,None]).round().clamp(-127,127).to(torch.int8)
  f.write(struct.pack('<2I',l,R))
  for t in(out,c['con'],s):f.write(t.contiguous().numpy().astype('<f4').tobytes())
  f.write(q.contiguous().numpy().tobytes());print(l,'M の量子化のずれ %.5f 倍率 %.3f'%(float(((q*s[:,None]-M)**2).sum()/(M**2).sum()),c['gam']));Qd.append(dict(out=out,con=c['con'],M=q.float()*s[:,None]))
f.close();torch.save(Qd,'fix.pt')
