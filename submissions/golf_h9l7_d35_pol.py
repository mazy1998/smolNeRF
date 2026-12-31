from numpy import*
y,x=mgrid[-50:50,-50:50]
q=frombuffer(rb"Y`;bHPU]TX@URGVJXSU`T[PZHMQeUN9\LBJ^;QPCB]RC:^'VZVCS$Ia[KFg6mRRSI^FQ-/g@rqA1WLDbqX$IQR(8`O_XlS_mFL9OMGhX-fLe}7PS&\pJ79vQq\E7NP]h/S~#TU~TYZ#L#dCWc]]-E#aDW~i~H7:iZe",'B').reshape(18,9)/35-2.3
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@q[1:4]*2+q[0])
  for _ in' '*7:h=sin(h@q[5:14]+q[4]+g)
  u=h@q[14:].T;e=exp(-u[:,:,:1].clip(0)/12);o=o*e+(1-e)/(1+exp(-u[:,:,1:]))
 return o*(1+c@[.06,-.05,.19])