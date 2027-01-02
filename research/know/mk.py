import sys,random,numpy as np
sys.path.insert(0,'/home/claude/d2')
from build import enc,HEAD,K,PAD,tk
TN=768
L=lambda f:[x.rstrip('\n').split('|') for x in open('/home/claude/know/'+f,encoding='utf-8') if x.strip()]
ja,en=L('ja.txt'),L('en.txt');Q=[(q,a,1) for q,a in ja]+[(q,a,0) for q,a in en]
bad=[(q,a) for q,a,j in Q if not K[np.array(enc(q+a))].all()];print('使えない単語がある質問',len(bad),bad[:20])
ask={1:'これから出す質問に、答えの言葉だけで答えてください。説明はいりません。\n\n',0:'Answer each of my questions with just the answer itself. No explanation.\n\n'}
docs=[]
for j,per in((1,12),(0,12)):
  I=[i for i,x in enumerate(Q) if x[2]==j and (x[0],x[1]) not in bad];random.Random(5).shuffle(I)
  n=-(-len(I)//per)
  for d in range(n):
    sel=I[d::n];ids=enc(HEAD+ask[j]);sp=[]
    for t,i in enumerate(sel):
      q,a,_=Q[i]
      ids=enc(HEAD+ask[j]+q+'<|eot|><|start|>assistant') if t==0 else ids+enc('<|start|>user<|message|>'+q+'<|eot|><|start|>assistant')
      ids+=enc(' to=user<|message|>');s=len(ids);ids+=enc(a);sp.append((s,len(ids),i));ids+=enc('<|eot|>')
    assert len(ids)<=TN,len(ids)
    docs.append((ids,sp,j))
I=np.full((len(docs),TN),PAD,np.int32);P=np.zeros(len(docs),np.int32);N=np.zeros(len(docs),np.int32);J=np.zeros(len(docs),bool);S=[]
for d,(ids,sp,j) in enumerate(docs):
  I[d,:len(ids)]=ids;P[d]=sp[0][0];N[d]=len(ids);J[d]=bool(j);S+=[(d,s,e,i) for s,e,i in sp]
  assert K[np.array(ids)].all()
print(len(docs),'本',N.sum(),'語',len(S),'問', '答えの長さ',np.mean([e-s for _,s,e,_ in S]))
print(tk.decode(docs[0][0][:int(docs[0][1][3][1])],skip_special_tokens=False)[-700:])
np.savez_compressed('/home/claude/know/glimmer-know.npz',kn_ids=I,kn_p=P,kn_n=N,kn_ja=J,kn_span=np.array(S,np.int32),kn_q=np.array([q for q,_,_ in Q]),kn_a=np.array([a for _,a,_ in Q]),kn_j=np.array([bool(j) for *_,j in Q]))
