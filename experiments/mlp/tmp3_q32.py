from numpy import *
n=0
for c in rb"1i4e%Z%6HX%Q[#>@7#k^>'8I]2~vrV\:>Fcoop)Riz&fh]fw3#P0{)v-{CP4o6;@{qk|:\mQbJ8+\2t=NOzU_E~ga|T#-3jULpaEud$FHMcm[o9JU_<4eUE<IV.JZ8:dNLmt9WMhZ?`Z.lM:89C@DW13%k7o%bcfe?mECm+WV%,ZB5}V[Ba'TY0pRgKykG1EXp2\K\ymdJ\OQ*L+0ZOi-T}LR-":n=n*92+c-35
a=(array([n>>i*5&31for i in range(284)])-15.5)*.14093
def r(p,f):
 m=100;k=arange(m*m);t=p[:3,3]
 x=t+c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f*c_[2.8:5.4:28j][:,None]
 x[:,:,0]=abs(x[:,:,0])
 h=sin(x@a[:24].reshape(3,8)+a[24:32])
 for i in 32,104,176:h=sin(h@a[i:i+64].reshape(8,8)+a[i+64:i+72])
 z=1/(1+exp(h@a[248:280].reshape(8,4)+a[280:]))
 return(-diff(cumprod(z[:,:,:1],0),1,0,1)*z[:,:,1:]).sum(0).reshape(m,m,3)*(1+t@[.052,-.037,.058])
