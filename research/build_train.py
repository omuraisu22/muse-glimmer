# 学習用の文章 (採点用・手がかり用とは重ならない)
from build import *
z=np.load('/mnt/user-data/outputs/sel/glimmer-data2.npz')
used={z[f'{k}_ids'][i].tobytes() for k in('ev','val','cal') for i in range(len(z[f'{k}_ids']))}
Q={'nemotron_ml_stem_ja':90,'perfectblend':210,'opencodeinstruct':90,'nemotron_cp_python':20,'nemotron_if_v3':50,'nemotron_math_v2':25,'nemotron_science_rqa':20,'cascade_rl_rlhf':30,'nemotron_science_mcq':10,'cascade2_mopd':10,'ultrachat':10}
p={k:.05 for k in Q};p['nemotron_ml_stem_ja']=.9;p['ultrachat']=.9;p['nemotron_cp_python']=.2
d=take('/home/claude/train0.parquet',{**Q,'_p':p},11,effort=('low','medium'))+magpie(0,38000,460,12)
f=lambda x:np.array(x+[PAD]*(TN-len(x)),np.int32).tobytes()
n0=len(d);d=[x for x in d if f(x[0]) not in used];random.Random(13).shuffle(d)
I,P,N,J,S=pack(d);print(n0,len(d),'日本語',J.sum(),'答えの単語',(N-P).sum(),'単語',N.sum())
np.savez_compressed('/mnt/user-data/outputs/sel/glimmer-train2.npz',tr_ids=I,tr_p=P,tr_n=N,tr_ja=J,tr_src=S)
