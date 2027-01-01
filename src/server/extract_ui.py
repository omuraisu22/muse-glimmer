import hashlib,struct,os,shutil
exec(open('ui2.py').read().split("def kind")[0])
R=lambda off:p.get_rva_from_offset(off)
T={R(o):('n',n) for o,n in names}; T.update({R(o):('e',e) for o,e in etag}); T.update({R(o):('d',i) for i,(o,_,_) in enumerate(g)})
t=[s for s in p.sections if s.Name.startswith(b'.text')][0]; c=t.get_data(); base=t.VirtualAddress; ev=[]
for i in range(len(c)-7):
    if c[i] in(0x48,0x4c) and c[i+1]==0x8d and (c[i+2]&0xc7)==5:
        a=base+i+7+struct.unpack_from('<i',c,i+3)[0]
        if a in T: ev.append((i,)+T[a])
print(len(ev),ev[:9])
sha={}
for i,(o,n,x) in enumerate(g):
    sha[hashlib.sha256(d[o:o+n]).hexdigest()]=i; sha[hashlib.sha256(x).hexdigest()]=i
print('etag一致',sum(e.strip(b'"').decode() in sha for _,e in etag))
D=[(e[0],e[2]) for e in ev if e[1]=='d']; print(len(D),D[:3],D[-3:], [x[1] for x in D]==list(range(len(D))))
NT={R(o):n for o,n in names}
hits=[]
lo,hi=D[0][0]-3000,D[-1][0]+3000
for i in range(lo,hi):
    a=base+i+4+struct.unpack_from('<i',c,i)[0]
    for k in(0,1,4):
        if a+k in NT: hits.append((i,NT[a+k]))
print('名前の参照',len(hits),len({h[1] for h in hits})); 
mm=sorted([(i,'d',x) for i,x in D]+[(i,'n',n) for i,n in hits]); 
for x in mm[:14]: print(x)
print('----')
N={}
for i,x in D:
    c_=[n for h,n in hits if 0<i-h<40]
    N[x]=c_[-1] if c_ else None
for i in N:
    if N[i] is None: print(i,len(g[i][2]),g[i][2][:90],'前後',N.get(i-1),N.get(i+1), d[0:0], [ (m.decode()) for m in __import__('re').findall(rb'[A-Za-z0-9_./-]{4,16}',c[D[i][0]-60:D[i][0]+40])])
import pickle; pickle.dump((N,[x[2] for x in g]),open('ui.pkl','wb'))
