from numpy import*
y,x=mgrid[-50:50,-50:50]
q=frombuffer(rb"GTWZ[RE9_VTYk?SROHQjKhIMIe5AIOKXPSOTH3BRX[JJ^`VgIX\HJ9PZNIAPK]N[NGJ8GINUGIbW]Ma[P+AIV[=G[JOXkd5VQHPUNMTHWILR<SB]Mg<RKI:G~[~H].K[1x-+VX'#?#lClyN<ci\UZKTHPAXUEbZTJG~E>fF~^gZWYKOJHGZOD^[QJG}G@`KwHXRUVWJQEQ`OBU`VMLkOJNWa",'B').reshape(9,24)/23-3.5
R=sin(arange(1,577).reshape(24,24)**2)*.43
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@q[1:4]*2+q[0])
  for _ in' '*5:h=sin(h@R+q[4]+g)
  u=h@q[5:].T;e=exp(-u[:,:,:1].clip(0)/12);o=o*e+(1-e)/(1+exp(-u[:,:,1:]))
 return o*(1+c@[.06,-.05,.19])