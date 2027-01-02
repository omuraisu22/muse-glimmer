# V180 の計画: plan5.py と同じ計算で、CPU の層を a.cpu にしたときの配り方に、CPU の層の FFN (q2_K q2_K q3_K) を足す
import json,subprocess,sys
c,gpu,out=int(sys.argv[1]),sys.argv[2],sys.argv[3];seed=json.load(open(sys.argv[4])) if len(sys.argv)>4 else {}
print(subprocess.run(['python3','/home/claude/v160/plan5.py','--cpu',str(c),'--d3','0.92','--gpu',gpu,'--out',out],capture_output=True,text=True).stdout)
P=json.load(open(out))
for l in range(11,c):P.update({f'blk.{l}.ffn_gate.weight':'q2_K',f'blk.{l}.ffn_up.weight':'q2_K',f'blk.{l}.ffn_down.weight':'q3_K'})
json.dump(P,open(out,'w'),indent=0);N=sum(seed.get(k)!=v for k,v in P.items());print(len(P),'枚、もとの計画とちがうもの',N)
