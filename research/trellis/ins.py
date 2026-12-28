import re,collections,sys,subprocess
t=subprocess.run(['nvdisasm','-c',sys.argv[1]],capture_output=True,text=True).stdout;secs=re.split(r'\n(?=\s*\.section\s+\.text\.)',t)
for s in secs:
    m=re.search(r'\.section\s+\.text\.(\S+?),',s)
    if m and re.search(sys.argv[2],m[1]):
        reg=re.search(r'SHI_REGISTERS=(\d+)',s);pos={};k=0;ins=[]
        print(m[1][:60],'レジスタ',reg and reg[1])
        for ln in s.split('\n'):
            a=re.search(r'/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z0-9_.]+)',ln)
            if a:k+=1;ins.append(a[1])
            b=re.match(r'^\s*(\.L_x_\d+):',ln)
            if b:pos[b[1]]=k
            b=re.search(r'BRA\S*\s.*?(\.L_x_\d+)',ln)
            if b and b[1] in pos and k-pos[b[1]]>40:c=collections.Counter(x.split('.')[0] for x in ins[pos[b[1]]:k]);print('   くり返し',k-pos[b[1]],'命令',c.most_common(14))
