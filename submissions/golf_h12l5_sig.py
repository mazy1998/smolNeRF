from numpy import*
y,x=mgrid[-50:50,-50:50]
q=frombuffer(rb"TQX:?LGJMcK^R]4DQZL]]_D>0MI\Q]DGXdMXDP_86N<hC3KDIW<TLThWQRMOL`aTdNH/8CZc9XbpR[cRV=AKOZCYIKXagSCJ]VW]TDTG4[\3XVUGY;N\[W*>aT/AklB?9G;CDXClP\Y0QTR[TREX6CFPC#>L8>Q=FBQ\\b_QN@YIE@@RE[U>R5OXHXBDIQL[;QiVZL8lF=l>BP~A^e,<#^~~3M}M/8787gEE7GvT57:@5bEA<(gbO8>O=]?6",'u1').reshape(21,12)/30-2.68
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0;T=1
 for t in r_[2.8:5.3:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@q[1:4]*2+q[0])
  for _ in' '*5:h=sin(h@q[5:17]+q[4]+g)
  u=h@q[17:].T;e=exp(-u[:,:,:1].clip(0)/12);o+=T*(1-e)/(1+exp(-u[:,:,1:]));T*=e
 return o*(1+c@[.06,-.05,.17])
