from numpy import *
b=frombuffer(rb"[9@M89:LILIL8X=LH8HL9<:99M9MH9MH8=M=<H9L<(5L<<<I8XH=I8L8HLIKH99H9MH<II8M;<9I<L9LI9L8IH48MIL8MEO","u1")-35.
a=(c_[b//16,b//4%4,b%4].ravel()-1.5)*1.71404
def r(p,f):
 m=100;k=arange(m*m);t=p[:3,3]
 x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[2.8:5.4:28j][:,None]
 x[:,:,0]=abs(x[:,:,0])
 h=sin(x@a[:24].reshape(3,8)+a[24:32])
 for i in 32,104,176:h=sin(h@a[i:i+64].reshape(8,8)+a[i+64:i+72])
 z=1/(1+exp(h@a[248:280].reshape(8,4)+a[280:284]))
 return(-diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3)*(1+t@[.061,-.063,-.03])
