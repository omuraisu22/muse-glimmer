import torch,struct,sys,numpy as np
CO=torch.load('cols.pt',weights_only=False);E=6656;F=19968;f=open(sys.argv[1],'wb');mg=float(sys.argv[2]) if len(sys.argv)>2 else 1.0
f.write(struct.pack('<8s4I',b'MUSECOL1',len(CO),E,F,0))
for l,c in enumerate(CO):
  R=[r for r in c['res'] if r[1]==mg];j=min(range(len(R)),key=lambda i:R[i][4]);D=R[j][0];assert c['DS'][j]==D;ix=c['od'][:D].sort()[0].numpy().astype('<i4')
  f.write(struct.pack('<2I',l,D));f.write(ix.tobytes())
  for k in('tD','bi','sd'):f.write(c[k][j].numpy().astype('<f4').tobytes())
  print(l,D,[float(x) for x in R[j][2:]],'元',[float(x) for x in R[-1][2:]])
