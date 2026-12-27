import os,sys
os.environ['GG']='/home/claude/dl/omko.gguf'
sys.argv=['x','/home/claude/dl/omko.gguf','seqq.json','x']
exec(open('cmp.py').read().split("d,t,o=T['token_embd.weight'];ty=TY")[0])
from fmt import *
s2=open('sp.py').read().split("C=np.load")[0].replace('from run import *','');exec(s2)
Me=json.load(open('/home/claude/dl/q2k/meta.json'))
def K2(l,x):
  n=f'blk.{l}.ffn_{x}.weight';d,t,b=Me[n];return deq(bytearray(open('/home/claude/dl/q2k/'+n,'rb').read()),d[0]*d[1],t,(d[1],d[0]))
NF=19968;NL=11
FR=[.08,.12,.16,.2,.25,.3,.4]
cond=[('今のV110',None),('40%',('t',.4)),('30%',('t',.3)),('20%',('t',.2)),('12%',('t',.12)),('上位20%固定',('k',.2))]
Cal=json.load(open('seqc.json'));nq=len(S);nk=len(Cal);nc=len(cond)
def emb(SS):
  d,t,o=T['token_embd.weight'];ty=TY[t];r=d[0]//ty[1]*ty[2];return rms(torch.stack([deq(rd(B+o+int(i)*r,r),d[0],t,(d[0],)) for s in SS for i in s['ids']]).float()).view(len(SS),Tn,-1)
