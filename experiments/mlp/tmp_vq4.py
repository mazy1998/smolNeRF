from numpy import *
b=frombuffer(rb"X|u8[m,^Rd*L&VbbzT/@g9i?}?Mtps[&-<\ld,y)*}8^3?6@/sO;Lb=;_vI?0i}4}BsU[Up","u1")[:,None]+0.
a=(sin(b*[1,3.249,6.473,10.556])+sin(b*[3.3,5.6,7.9,10.2])).ravel()*.88353
def r(p,f):
 m=100;k=arange(m*m);t=p[:3,3]
 x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[2.8:5.4:28j][:,None]
 x[:,:,0]=abs(x[:,:,0])
 h=sin(x@a[:24].reshape(3,8)+a[24:32])
 for i in 32,104,176:h=sin(h@a[i:i+64].reshape(8,8)+a[i+64:i+72])
 z=1/(1+exp(-(h@a[248:280].reshape(8,4)+a[280:284])))
 return(-diff(cumprod(1-z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3)*(1+t@[.061,-.041,-.004])
