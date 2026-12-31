from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def rays():
 a=np.load(ROOT.parents[1]/'data/train_data.npz')
 im=a['images']
 poses=a['poses']
 f=float(a['focal'])
 j,i=np.mgrid[-49.5:50,-49.5:50].astype('f')
 d=np.stack([i/f,-j/f,i*0-1],-1).reshape(-1,3)
 parts=[]
 for p,rgb in zip(poses,im):
  o=p[:3,3]
  v=d@p[:3,:3].T
  b=(np.array([[-.69,-1.19,-.60],[.69,1.19,1.07]],'f')[:,None]-o)/v
  near=b.min(0).max(1).clip(2.75)
  far=b.max(0).min(1).clip(None,5.35)
  mask=near<far
  parts.append(np.c_[v,np.broadcast_to(o,v.shape),near,far-near,rgb.reshape(-1,3)][mask])
 return np.concatenate(parts)
if __name__=='__main__':
 x=rays()
 print(x.shape,x[:,7].mean(),(x[:,8:].max(1)>0).sum())
