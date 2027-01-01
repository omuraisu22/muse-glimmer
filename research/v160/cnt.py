import subprocess,re,sys,collections
def fns(f):
    o=subprocess.run(['cuobjdump','-sass',f],capture_output=True,text=True).stdout;F={};cur=None
    for x in o.splitlines():
        m=re.search(r'Function : (\S+)',x)
        if m:cur=m[1];F[cur]=[];continue
        m=re.match(r'\s+/\*([0-9a-f]{4,})\*/\s+(.*?);',x)
        if m and cur:F[cur].append((int(m[1],16),m[2]))
    return F
def loops(I):  # 後ろ向きの BRA = ループ。いちばん内側の大きいものの命令を数える
    L=[]
    for a,t in I:
        m=re.search(r'BRA\S*\s+(?:`\(\S+\)|0x([0-9a-f]+))',t)
        if m and m[1] and int(m[1],16)<a:L.append((int(m[1],16),a))
    return L
for f in sys.argv[1:]:
    for n,I in fns(f).items():
        if not re.search(r'v8|v15|v20|ex|tr3_mv1|actin',n):continue
        L=loops(I);best=None
        for s,e in L:
            b=[t for a,t in I if s<=a<=e];inner=not any(s<=s2 and e2<e for s2,e2 in L if (s2,e2)!=(s,e))
            if inner and (best is None or len(b)>len(best)):best=b
        if not best:continue
        op=collections.Counter((re.sub(r'^@!?U?P\d+\s+','',t).split()[0].split('.')[0]) for t in best)
        print(f.split('/')[-1],n,'ループの命令',len(best),dict(op.most_common(14)))
