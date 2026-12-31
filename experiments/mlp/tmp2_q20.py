from numpy import *
b=frombuffer(rb"yg##'/yz###6#6ygunV{#6yg#6u['Bygu[##u[yg##'/#6#6#6un#6yz###6yg'/'/'Byz'B'/u[#6u['B###6yg'B'/'/#6##u[u['Bun##yg####ygu[u[u[#6#6##'/'/#6'B'Bygygyz'/'/#6'B'Byg#6##ununyhyzu[#6ygyzu[#6ygyz'Bunyg","u1")-35.
b=b[::2]*92+b[1::2]
a=(c_[b//400,b//20%20,b%20].ravel()-9.5)*.00057
def r(p,f):
 m=100;k=arange(m*m);t=p[:3,3]
 x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[2.8:5.4:28j][:,None]
 x[:,:,0]=abs(x[:,:,0])
 h=sin(x@a[:24].reshape(3,8)+a[24:32])
 for i in 32,104,176:h=sin(h@a[i:i+64].reshape(8,8)+a[i+64:i+72])
 z=1/(1+exp(h@a[248:280].reshape(8,4)+a[280:284]))
 return(-diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3)*(1+t@[.048,-.028,-.244])
