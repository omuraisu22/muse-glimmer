from alloc import *
# 配り方を変えない (今の入れ物の bit のまま) で、形式だけ新しくしたとき / FFN は今のままで注意だけ、など
import itertools
def D(b):  # 新しい形式の、bit と誤差 (対数でつなぐ)
    x=sorted(NEW);return float(np.exp(np.interp(b,x,[np.log(NEW[k]) for k in x])))
for nm,f in (('FFN も注意も、同じ bit で新しい形式',lambda t:1),('注意だけ',lambda t:t[0]=='a'),('FFN だけ',lambda t:t[0]=='f')):
    k=np.zeros(2)
    for (l,t,n,b,d),s in zip(it,S):
        k+=s*(D(b)/d if f(t) and not(t[0]=='f' and l<11) else 1)
    print(nm,'日本語 %.3f 英語・コード %.3f'%tuple(k))
print('今の配り方 (平均 bit)  FFN 0-10 / 11-19 / 20-30 / 31-41 / 42-51, 注意 …')
