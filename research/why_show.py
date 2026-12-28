import re,ast,sys
for ln in open('/home/claude/why/why.log'):
  m=re.match(r'(\d+) \d+秒 (\{.*\})',ln)
  if not m or '収支 FFN' not in ln:continue
  l=int(m[1]);r=ast.literal_eval(m[2]);d=r['ずれ・大きさ・共通分'];f=r['ffn'];a=r['収支 注意'];b=r['収支 FFN'];n=lambda v:v[1]+v[2]
  s='%2d 状態 C.%04d D.%04d E.%04d 大きさC%.2f D%.2f|'%(l,d['C'][0]*1e4,d['D'][0]*1e4,d['E'][0]*1e4,d['C'][1],d['D'][1])
  for nm,q in(('注意',a),('FFN',b)):
    if 'D前' in q:s+=' %s 新しいずれ%.4f→%.4f 自動修正%.4f→%.4f 差引%+.4f→%+.4f|'%(nm,q['D前'][1],q['D'][1],q['D前'][2],q['D'][2],n(q['D前']),n(q['D']))
  if 'up前' in f:s+=' gate %.3f→%.3f(大きさ抜き%.3f→%.3f) up %.3f→%.3f(%.3f→%.3f, 大きさ%.2f→%.2f)'%(f['gate前'][0],f['gate後'][0],f['gate前'][1],f['gate後'][1],f['up前'][0],f['up後'][0],f['up前'][1],f['up後'][1],f['up前'][2],f['up後'][2])
  print(s)
