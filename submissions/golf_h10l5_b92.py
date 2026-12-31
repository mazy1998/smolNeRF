from numpy import*
y,x=mgrid[-50:50,-50:50]
q=((frombuffer(rb"PMDJRPVHCP\dA6DPNJXWBI7G?XcjFJYiIeGOg@3@OTNKBWXWIPMeKBJHPbXZNBP=IHY[LX`cUV[I^NFDPVA[MSM]U[@J[dTdRBOJ<[_?VVIEWAQ[VVBGVVB=f[HP=VGGTXEV@]]BCP_XZHCaF@BFAF@M#M~NWH\ONOSQVOYQMLNOSQTOXQMMOORORQSQLO",'u1')-80.5)/18).reshape(19,10)
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0;T=1
 for t in r_[2.8:5.3:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@q[1:4]+q[0])
  for _ in' '*5:h=sin(h@q[5:15]+q[4]+g)
  u=h@q[15:].T;e=exp(-u[:,:,:1].clip(0)/12);o+=T*(1-e)*u[:,:,1:].clip(0,1);T*=e
 return o*(1+c@[.06,-.05,.11])
