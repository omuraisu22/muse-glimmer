import os,sys,time
os.environ.update(RETUNE_ROOT='/tmp/zz',RETUNE_DLL='/home/claude/lc/bt2/bin/libggml-base.so',RETUNE_OLD='/home/claude/dl/omko.gguf',RETUNE_Q8='/home/claude/dl/q8.gguf')
sys.path.insert(0,'/home/claude/v8')
import glimmer_core as gc_
from glimmer_core import *
torch.set_num_threads(2)
D={};b=open('/tmp/dump.bin','rb').read();p=0
while p<len(b):
    nm=b[p:p+64].split(b'\0')[0].decode();ne=np.frombuffer(b,np.int32,4,p+64);n=int(np.prod(ne));D[nm]=torch.from_numpy(np.frombuffer(b,np.float32,n,p+80).copy()).view(*[int(x) for x in ne[::-1]]);p+=80+4*n
print({k:tuple(v.shape) for k,v in list(D.items())[:16]})
ex=lambda x,w:x.float()@w.float().T
gc_.lin=ex
A=Gguf(OLD);ids=np.fromfile('/tmp/ids.bin',np.int32);uni=np.unique(ids)
x=table([(A,int(i)) for i in uni],uni)(ids[None]).float()
rel=lambda a,b:float(((a.squeeze()-b.squeeze())**2).sum()/(b.squeeze()**2).sum())
print('embd_norm',rel(x,D['embd_norm']))
for l in range(4):
    g=norms(A,l);n_=lambda k:f'blk.{l}.{k}.weight';w={k:A.w(n_(k)).float() for k in AT}
    x=(D[f'l_out-{l-1}'] if l else D['embd_norm']).view(1,-1,E)
    X=rms(x)*g['attn_norm'];r={'attn_norm':rel(X,D[f'attn_norm-{l}'])};X=D[f'attn_norm-{l}'].view(1,-1,E);T=X.shape[1]
    q=rms(ex(X,w['attn_q']).view(1,T,32,128))*g['attn_q_norm'];k=rms(ex(X,w['attn_k']).view(1,T,2,128))*g['attn_k_norm'];v=ex(X,w['attn_v']).view(1,T,2,128)
    r['q']=rel(q,D[f'Qcur_normed-{l}']);r['k']=rel(k,D[f'Kcur_normed-{l}'])
    q,k=D[f'Qcur_normed-{l}'].view(1,T,32,128).transpose(1,2),D[f'Kcur_normed-{l}'].view(1,T,2,128).transpose(1,2)
    if g['rope']:q,k=rope(q),rope(k)
    r['q_rope']=rel(q.transpose(1,2),D[f'Qcur_rope-{l}']) if f'Qcur_rope-{l}' in D else None;r['k_rope']=rel(k.transpose(1,2),D[f'Kcur_rope-{l}']) if f'Kcur_rope-{l}' in D else None
    o=F.scaled_dot_product_attention(q,k.repeat_interleave(16,1),v.transpose(1,2).repeat_interleave(16,1),is_causal=True).transpose(1,2).reshape(1,T,4096)
    r['attn_out']=rel(o,D[f'attn_out-{l}'])
    ga=ex(X,w['attn_gate']);r['gate']=rel(ga,D[f'attn_gate_proj-{l}']);o=D[f'attn_out-{l}'].view(1,T,4096)*torch.sigmoid(D[f'attn_gate_proj-{l}'].view(1,T,4096));r['gated']=rel(o,D[f'attn_gated-{l}'])
    oo=ex(o,w['attn_output']);r['o_proj']=rel(oo,D[f'attn_o_proj-{l}']);y=x+rms(D[f'attn_o_proj-{l}'].view(1,T,E),1e-8)*g['post_attention_norm'];r['ffn_inp']=rel(y,D[f'ffn_inp-{l}'])
    w={k:A.w(n_(k)).float() for k in FF};y=D[f'ffn_inp-{l}'].view(1,T,E);z=rms(y)*g['ffn_norm'];r['ffn_norm']=rel(z,D[f'ffn_norm-{l}']);z=D[f'ffn_norm-{l}'].view(1,T,E)
    f=ex(F.silu(ex(z,w['ffn_gate']))*ex(z,w['ffn_up']),w['ffn_down']);r['ffn_out']=rel(f,D[f'ffn_out-{l}']);h=y+rms(D[f'ffn_out-{l}'].view(1,T,E),1e-8)*g['post_ffw_norm'];r['l_out']=rel(h,D[f'l_out-{l}'])
    print(l,{a:(None if c is None else float('%.2g'%c)) for a,c in r.items()},flush=True)
