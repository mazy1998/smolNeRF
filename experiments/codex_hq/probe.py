import numpy as np
from PIL import Image
a=np.load('data/train_data.npz')
im=a['images']
poses=a['poses']
f=float(a['focal'])
Image.fromarray((im[:20].reshape(4,5,100,100,3).transpose(0,2,1,3,4).reshape(400,500,3)*255).astype('uint8')).save('experiments/codex_hq/train.png')
m=im.max(-1)>0
for off in [50,49.5,49,49.75,49.25]:
 x=np.mgrid[-.72:.72:.024,-1.2:1.2:.024,-.65:1.1:.024].reshape(3,-1).T.astype('f')
 for i,p in enumerate(poses):
  u=(x-p[:3,3])@p[:3,:3]
  q,r=(off+u[:,:2]*np.array([-f,f],'f')/u[:,2:]).round().astype(int).T
  x=x[m[i,r.clip(0,99),q.clip(0,99)]]
 print(off,x.shape,x.min(0),x.max(0))
