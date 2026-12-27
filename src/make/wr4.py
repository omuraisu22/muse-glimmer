import torch,numpy as np,struct
C=torch.load('cal3.pt',weights_only=False);KS=[.04];E=6656;F=19968;R=512
ae=np.memmap('calib.bin',np.uint8,'r')
hd=bytearray(88+64*16);struct.pack_into('<8s4I',hd,0,b'MUSECAL3',len(C),E,F,1);struct.pack_into('<1f',hd,24,*KS)
for l in range(len(C)):struct.pack_into('<IIQ',hd,88+16*l,l,R,0)
f=open('calib4.bin','wb');f.write(hd);rec=(3*F+7)*4;w=lambda t:f.write(np.ascontiguousarray(np.asarray(t),'<f4').tobytes())
def i8(M):
  s=M.abs().amax(1).clamp_min(1e-12)/127;return s,(M/s[:,None]).round().clamp(-127,127).to(torch.int8)
for l,c in enumerate(C):
  o=len(hd)+l*rec;w(np.frombuffer(ae[o:o+F*4].tobytes(),'<f4'));w(c['sc']);w(c['wx']);t=np.zeros(16,'<f4');t[:1]=c['thr'][:1];w(t);w(c['bi']);w(c['sd'])
  ps,P=i8(c['P']);w(ps);Ms=[i8(c['M'][k][:R]) for k in range(1)]
  for k in range(1):w(c['mc'][k]);w(c['M'][k][R]);w(Ms[k][0])
  f.write(P.numpy().tobytes())
  for k in range(1):f.write(Ms[k][1].contiguous().numpy().tobytes())
f.close();print(len(C))
