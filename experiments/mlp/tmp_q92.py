from numpy import *
a=(frombuffer(rb"r_#47W;vFYVOK=FGJ[;7wtUJTKkRd7P=XfYPECDsC;?Y_]`NWCL7FFWK?\^NGKVJ\RDNlGA`LFd`Tc?H_a[dRB8@HbZYYOSKEPLBVXYZa1[\IX>VI2FK\ULJ1YK-Q<A1SmRDJXSMXK?XEOEbFE;kHNkLU?^e\M`?KH[XAKAEO=HWf>W@Vah-ZPOONP@3X^N:?Y_VhSPKG@mNQP_SGTQIAaUT=`/OWL=AVY@^AgYceANBW``P[=^AT[]`+LNWkACK)PON(XUO~BGO,caS:PT`Hc`V#RTY","u1")-80.5)*.05651
def r(p,f):
 m=100;k=arange(m*m);t=p[:3,3]
 x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[2.8:5.4:28j][:,None]
 x[:,:,0]=abs(x[:,:,0])
 h=sin(x@a[:24].reshape(3,8)+a[24:32])
 for i in 32,104,176:h=sin(h@a[i:i+64].reshape(8,8)+a[i+64:i+72])
 z=1/(1+exp(h@a[248:280].reshape(8,4)+a[280:]))
 return(-diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3)*(1+t@[.051,-.038,.065])
