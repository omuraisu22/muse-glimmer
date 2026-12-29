import json,os
def job(i,name,**env):
    p=f'loop/job-{i}.json';assert not os.path.exists(p);open(p+'.tmp','w',encoding='utf-8').write(json.dumps({"kind":"tool","name":name,"file":"glimmer_tr.py","env":{k:str(v) for k,v in env.items()}},ensure_ascii=False));os.replace(p+'.tmp',p)
job(180,'答えへの効き方を集める (約1時間半)',TR_MODE='grad',TR_BASE='V132',TR_NAME='g1',TR_DOCS=240)
T=dict(TR_MODE='make',TR_BASE='V130',TR_RANGE='24-31')
job('181a','試し b0: 手がかりなし (約10分)',TR_NAME='b0',**T)
for c,n,r,t in (('b','b1',1,.25),('c','b2',.5,.25),('d','b3',1,0),('e','b4',1,.5)):job('181'+c,f'試し {n}: 行 {r}、単語 {t} (約10分)',TR_NAME=n,TR_GRAD='g1',TR_ROW=r,TR_TOK=t,**T)
job(182,'一番良かった設定で V140 を作る (約40分)',TR_MODE='make',TR_NAME='V140',TR_GRAD='g1',TR_PICK='b0,b1,b2,b3,b4')
job(183,'倍率の学習で V141 を作る (約6時間、途中で止めても続きから)',TR_MODE='learn',TR_BASE='V140',TR_NAME='V141',TR_LR='5e-4')
