from numpy import *
b=frombuffer(rb"q%94:TI7:-rSJfZHTKAE7:MUT?@J;S9KT8n;A^U7VMS7DUTK9IL_ZVL:IBgJ:H@?MRCIS:7MK;J]SVTSKT9B?CdJLQSKLIK6C]^KAeSBL];KL.K.LCMLRAKK[mD_0L\B9L9KeB;TBLLU(V","u1")-35.
a=(c_[b//9,b%9].ravel()-4)*.54117
def r(p,f):
 m=100;k=arange(m*m);t=p[:3,3]
 x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[2.8:5.4:28j][:,None]
 x[:,:,0]=abs(x[:,:,0])
 h=sin(x@a[:24].reshape(3,8)+a[24:32])
 for i in 32,104,176:h=sin(h@a[i:i+64].reshape(8,8)+a[i+64:i+72])
 z=1/(1+exp(h@a[248:280].reshape(8,4)+a[280:284]))
 return(-diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3)*(1+t@[.055,-.04,.034])
