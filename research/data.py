import numpy as np,json,struct
b=open('/home/claude/dl/omko.gguf','rb').read(40<<20);p=[4];SZ={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def u(c):
  v=struct.unpack_from('<'+c,b,p[0])[0];p[0]+=struct.calcsize('<'+c);return v
def s_():n=u('Q');r=b[p[0]:p[0]+n];p[0]+=n;return r
def skip(t):
  if t==8:s_()
  elif t==9:
    k=u('I');n=u('Q')
    if k in SZ:p[0]+=SZ[k]*n
    else:
      for _ in range(n):skip(k)
  else:p[0]+=SZ[t]
u('I');u('Q');nk=u('Q');tok=None
for _ in range(nk):
  k=s_();t=u('I')
  if k==b'tokenizer.ggml.tokens':u('I');n=u('Q');tok=[s_() for _ in range(n)];break
  skip(t)
bs=list(range(33,127))+list(range(161,173))+list(range(174,256));cs=bs[:];n=0
for x in range(256):
  if x not in bs:bs.append(x);cs.append(256+n);n+=1
dec={chr(c):x for x,c in zip(bs,cs)};jp=np.zeros(len(tok),bool)
for i,t in enumerate(tok):
  try:
    s=bytes(dec[c] for c in t.decode('utf8')).decode('utf8');jp[i]=any('\u3040'<=c<='\u30ff' or '\u4e00'<=c<='\u9fff' for c in s)
  except Exception:pass
kana=np.zeros(len(tok),bool)
for i,t in enumerate(tok):
  try:s=bytes(dec[c] for c in t.decode('utf8')).decode('utf8');kana[i]=any('\u3040'<=c<='\u30ff' for c in s)
  except Exception:pass
keep=np.zeros(len(tok),bool);keep[json.load(open('/mnt/user-data/uploads/C:--MuseWorkspace/glimmer-vocab-v110.json'))['V110']]=True
print(len(tok),jp.sum(),kana.sum(),keep.sum())
rng=np.random.default_rng(7);Tn=448
def pick(a,nj,no):
  J=[];O=[];st=np.flatnonzero(a==200000)
  print('先頭記号',len(st));N=len(a)//Tn;order=rng.permutation(N)
  for i in order:
    w=a[i*Tn:(i+1)*Tn]
    if not keep[w].all():continue
    k=kana[w].mean()
    if k>.15 and len(J)<nj:J.append(w)
    elif k<.01 and len(O)<no:O.append(w)
    if len(J)>=nj and len(O)>=no:break
  print(len(J),len(O));return np.array(J+O)
tr=pick(np.fromfile('/home/claude/train.bin',np.int32),76,52);he=pick(np.fromfile('/home/claude/held.bin',np.int32),14,10)
C=json.load(open('/home/claude/sp/seqc2.json'));S=json.load(open('/home/claude/sp/seqq.json'));old=np.array([x['ids'] for x in C],np.int32);print('既存 keep率',keep[old].mean(),keep[np.array([x['ids'] for x in S])].mean())
cal=np.concatenate([tr,old]);perm=rng.permutation(len(cal));cal=cal[perm];print(cal.shape)
np.savez_compressed('/mnt/user-data/outputs/sel/retune-data.npz',calib=cal[:176],val=cal[176:],ev=np.array([x['ids'] for x in S],np.int32),evp=np.array([x['p'] for x in S]),evj=np.array([1]*6+[0]*3),held=he,heldj=np.array([1]*14+[0]*10),keep=np.array(json.load(open('/mnt/user-data/uploads/C:--MuseWorkspace/glimmer-vocab-v110.json'))['V110'],np.int32))
