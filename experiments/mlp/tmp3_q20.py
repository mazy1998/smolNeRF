from numpy import *
b=frombuffer(rb"k[,u4%YaK=Bs0NsfTgQVK.b0C;ro;(Z+TL66X|Ys>yCxCWC-G`Yd>gUnP(>iYvL[Cd?ZUW2}Cr]=G8T_;L2=B7fuL^Cw;4GLC%f&f<D4L8:lYHGFOKZdOubgYKGqFBT\;;M)Go7UTbY&Ky]mD(HO>eTODZbiKVUiXJ6wZ9Grf'K,PdTtjGKD]hPjLsW=Us","u1")-35.
b=b[::2]*92+b[1::2]
a=(c_[b//400,b//20%20,b%20].ravel()-9.5)*.25082
def r(p,f):
 m=100;k=arange(m*m);t=p[:3,3]
 x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[2.8:5.4:28j][:,None]
 x[:,:,0]=abs(x[:,:,0])
 h=sin(x@a[:24].reshape(3,8)+a[24:32])
 for i in 32,104,176:h=sin(h@a[i:i+64].reshape(8,8)+a[i+64:i+72])
 z=1/(1+exp(h@a[248:280].reshape(8,4)+a[280:284]))
 return(-diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3)*(1+t@[.055,-.039,.06])
