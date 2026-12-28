# 選んだ2ビット (R×B×256) と倍率 (R×B) を、その2の入れ物に詰める
import numpy as np
J=np.arange(32);COL=4*(2*(J&3)+(J>>4))+((J>>2)&3)  # j ビット目の列
def pack(own,sc):
    R,B,_=own.shape;o=np.asarray(own).reshape(R,B,8,32)[...,COL];w=(np.uint32(1)<<J.astype(np.uint32));A=((o&1)*w).sum(-1,dtype=np.uint32);Bb=((o>>1)*w).sum(-1,dtype=np.uint32)
    return np.concatenate((np.asarray(sc,np.float16).view(np.uint8).reshape(R,2*B),np.stack((A,Bb),-1).reshape(R,-1).view(np.uint8).reshape(R,-1)),1)
