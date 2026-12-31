from numpy import*
y,x=mgrid[-50:50,-50:50]
q=r_[*rb"GTWZ[RD9_VTXk@SQOHQjKhIMJf6AIOJXPSNUH4BRX[JJ^`WgIX\HJ9PZNIAPK]O[MGJ8GINUGIbW]Na[P+BIV\=G[JOXkd4VQHPUNNTHWILR<RB]Mg<RJI9G~[~H]/KZ2w/*VY'#=#mClyM?ci\UZJUGQ@XUEb[TIG~E>fE~^gZXZKPIHGZOC][RJH}H@_JxHWRUVWJPEQ`OAT_VMNlPIMWb"].reshape(9,24)/23-3.5
R=sin(arange(1,577).reshape(24,24)**2)*.43
def r(p,f):
 *A,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@A;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X.T[0]=abs(X.T[0]);h=g=sin(X@q[1:4]*2+q[0])
  for _ in' '*5:h=sin(h@R+q[4]+g)
  e=exp(-(h@q[5:6].T).clip(0)/12);o=o*e+(1-e)/(1+exp(-h@q[6:].T))
 return o*(1+c@[.06,-.05,.19])