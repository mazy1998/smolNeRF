from numpy import *
n=0
for c in rb"$8bBtRQ|B>~Fe7Y1+S}lk3)16f]l~I.C=sp(.bh$KyG+0H'K9f0</;9I>/r&LRu\1W.#]b+?F2La?42h,Cs'VaeuGoQ`8,)n}Dz#~V~*HtJZAyaY(0aU]{F`_o@TqpJNP_1p%%:}*%4M-2Cl5=c^&/%:6)bb1}p]h_Jn(l-n@P7ksI(":n=n*92+c-35
a=(array([n>>i*4&15for i in range(284)])-7.5)*.34281
def r(p,f):
 m=100;k=arange(m*m);t=p[:3,3]
 x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[2.8:5.4:28j][:,None]
 x[:,:,0]=abs(x[:,:,0])
 h=sin(x@a[:24].reshape(3,8)+a[24:32])
 for i in 32,104,176:h=sin(h@a[i:i+64].reshape(8,8)+a[i+64:i+72])
 z=1/(1+exp(h@a[248:280].reshape(8,4)+a[280:]))
 return(-diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3)*(1+t@[.057,-.038,.055])
