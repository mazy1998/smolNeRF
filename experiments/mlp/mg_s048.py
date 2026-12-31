from numpy import *;a=(frombuffer(rb"L*NMJA6\P?cNGSBedGf8WDF=Ug7MC[`bFYB8I@PPWOPGZS=gcR^HRMJcMiPAKcO/AFjbf\`GFSLIkNUVMMh_H=\KY7PVYLINIUTTSTNI*xH9n~[.6Qh`bRV==Vhb^RU>InlaMMEH~ENm","B")-80.5)*.048;w=a[:-4].reshape(-1,8)
def r(p,f):
 m=100;k=arange(m*m);t=p[:3,3];d=c_[k%m-50,50-k//m,0*k-f]@p[:3,:3].T/f;o=0
 for s in r_[5.4:2.8:28j]:
  x=t+d*s;x.T[0]=abs(x.T[0]);h=sin(x@w[:3]+w[3])
  for _ in[0]*7:h=sin(h@w[4:12]+w[12])
  z=1/(1+exp(h@w[13:].T+a[-4:]));o+=(z[:,1:]-o)*z[:,:1]
 return o.reshape(m,m,3)*(1+t@[4,-3,8]/66)