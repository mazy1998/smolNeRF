from numpy import*
y,x=mgrid[-50:50,-50:50]
q=frombuffer(rb"GfLDVQRBHITXFDB]IbKVGK2ILPZkEI[_CWIQYFALCeMOF\WXGMSgAD=4Nu[lmJAH?@gjBMa\f_ZARJQS`W1Q^WWaRq6DQbkuWHD5Btp=[ZK7R-Shd`;FiN'CjeIK)PB>PMCiElWCEAXRwWJYDOO<HOTK#q~.z4;~$6?l[$SH(>(.?kY*WI0?)#GTSLV^D:",'u1').reshape(19,10)/30-2.68
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0;T=1
 for t in r_[2.8:5.3:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@q[1:4]*2+q[0])
  for _ in' '*5:h=sin(h@q[5:15]+q[4]+g)
  u=h@q[15:].T;e=exp(-u[:,:,:1].clip(0)/12);o+=T*(1-e)/(1+exp(-u[:,:,1:]));T*=e
 return o*(1+c@[.06,-.05,.19])
