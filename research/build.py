# 新しい文章の組: 本物の会話の形 (はじめの決まり文句＋質問＋答え) で、はじめから入れる
import pyarrow.parquet as pq,numpy as np,json,random,re,sys,collections
from tokenizers import Tokenizer
TN=768;tk=Tokenizer.from_file('tokenizer.json').compile();PAD=200018
enc=lambda s:list(tk.encode(s,add_special_tokens=False).ids)
keep=np.load('/mnt/user-data/outputs/sel/retune-data.npz')['keep'];K=np.zeros(202048,bool);K[keep]=True
def rows(f,cols=('source','reasoning_effort','turns')):
  p=pq.ParquetFile(f)
  for b in p.iter_batches(batch_size=256,columns=list(cols)):
    for r in b.to_pylist():yield r
def take(f,quota,seed,effort=None,need=200,maxp=460):
  """quota: 種類→本数。決まった乱数で、ばらけるように選ぶ"""
  rng=random.Random(seed);q=dict(quota);out=[];why=collections.Counter()
  for r in rows(f):
    s=r['source']
    if q.get(s,0)<=0:continue
    if effort and r['reasoning_effort'] not in effort:continue
    if rng.random()>quota.get('_p',{}).get(s,.5):continue
    u=r['turns'][-1];p,c=u['prompt_token_ids'],u['completion_token_ids']
    if len(p)>maxp or len(c)<min(need,120):why['長さ']+=1;continue
    ids=(p+c)[:TN]
    if len(ids)-len(p)<120:continue
    if not K[np.array(ids)].all():why['単語']+=1;continue
    out.append((ids,len(p),s));q[s]-=1
    if not any(v>0 for k,v in q.items() if k!='_p'):break
  print(f.split('/')[-1],len(out),dict(why),{k:v for k,v in q.items() if k!='_p' and v>0});return out
HEAD='<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-12-20.\n\nReasoning strength: 8.\n\nUse the appropriate recipient for each message:\n\n- "self": private reasoning and tool planning.\n- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>'
def magpie(lo,hi,n,seed):
  L=open('magpie.part','rb').read().rsplit(b'\n',1)[0].decode('utf-8').split('\n')[lo:hi];rng=random.Random(seed);rng.shuffle(L);out=[];bad=0
  for x in L:
    c=json.loads(x)['conversations'];u,a=c[0]['content'],c[1]['content']
    if len(a)<200 or '<|' in u+a:continue
    p=enc(HEAD+u+'<|eot|><|start|>assistant');ids=(p+enc(' to=user<|message|>'+a+'<|eot|>'))[:TN]
    if len(p)>460:continue
    if not K[np.array(ids)].all():bad+=1;continue
    out.append((ids,len(p),'magpie'))
    if len(out)==n:break
  print('magpie',len(out),'単語が足りない',bad);return out
def pack(d):
  I=np.full((len(d),TN),PAD,np.int32);P=np.zeros(len(d),np.int32);N=np.zeros(len(d),np.int32);J=np.zeros(len(d),bool)
  for i,(a,p,s) in enumerate(d):I[i,:len(a)]=a;P[i]=p;N[i]=len(a);J[i]=s in('magpie','nemotron_ml_stem_ja')
  return I,P,N,J,np.array([s for _,_,s in d])
if __name__=='__main__':
  # 見出しの切り方が本物と同じか
  r=next(x for x in rows('/home/claude/held.parquet') if x['source']=='nemotron_ml_stem_ja');p=r['turns'][0]['prompt_token_ids'];s=tk.decode(p,skip_special_tokens=False);print('切り方が同じ',enc(s)==p,len(p),HEAD[:60]==s[:60])
  one=lambda d,v=1.:{**d,'_p':{k:v for k in d}}
  ev=take('/home/claude/held.parquet',one({'nemotron_ml_stem_ja':8,'perfectblend':8,'opencodeinstruct':5,'nemotron_cp_python':1,'nemotron_if_v3':2,'nemotron_math_v2':1,'nemotron_science_rqa':1,'cascade_rl_rlhf':1}),1)+magpie(39000,39655,11,1)
  va=magpie(38000,39000,5,2)
  tr=take('/home/claude/train0.parquet',one({'nemotron_ml_stem_ja':32,'perfectblend':36,'opencodeinstruct':14,'nemotron_cp_python':4,'nemotron_if_v3':8,'nemotron_math_v2':4,'nemotron_science_rqa':3,'cascade_rl_rlhf':4,'nemotron_science_mcq':2,'cascade2_mopd':2},.02) if False else {**{'nemotron_ml_stem_ja':32,'perfectblend':36,'opencodeinstruct':14,'nemotron_cp_python':4,'nemotron_if_v3':8,'nemotron_math_v2':4,'nemotron_science_rqa':3,'cascade_rl_rlhf':4,'nemotron_science_mcq':2,'cascade2_mopd':2},'_p':{'nemotron_ml_stem_ja':.2,'perfectblend':.02,'opencodeinstruct':.02,'nemotron_cp_python':.02,'nemotron_if_v3':.02,'nemotron_math_v2':.02,'nemotron_science_rqa':.02,'cascade_rl_rlhf':.02,'nemotron_science_mcq':.02,'cascade2_mopd':.02}},3)
  rng=random.Random(4);rng.shuffle(tr);ja=[x for x in tr if x[2]=='nemotron_ml_stem_ja'];en=[x for x in tr if x[2]!='nemotron_ml_stem_ja']
  va+=ja[:3]+en[:8];tr=ja[3:]+en[8:]+magpie(0,38000,34,5);rng.shuffle(tr)
  D={}
  for k,d in(('ev',ev),('val',va),('cal',tr)):
    for n,a in zip(('ids','p','n','ja','src'),pack(d)):D[f'{k}_{n}']=a
    print(k,len(d),'日本語',int(D[k+'_ja'].sum()),'答えの単語',int((D[k+'_n']-D[k+'_p']).sum()),'平均の長さ',D[k+'_n'].mean().round())
  D['keep']=keep;np.savez_compressed('/mnt/user-data/outputs/sel/glimmer-data2.npz',**D)
