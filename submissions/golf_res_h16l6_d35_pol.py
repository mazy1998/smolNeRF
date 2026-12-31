from numpy import*
y,x=mgrid[-50:50,-50:50]
q=frombuffer(rb"RWe3J]'tQbP]h?XT\\JG/PcoN\M[<>NW]i5=etDeUPP:(MJ^G.a8EYrfPOC9J_a`kg>IAEe\O`O<PFh^#a~_Y^7+~#62tGY(P*XLVfGYi#9f,#=$O.PLX_JX_#<f.-8)[>(CSKWPV=EU<I#B",'B').reshape(9,16)/35-2.3
R=sin(arange(1,257).reshape(16,16)**2)*.6
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@q[1:4]*2+q[0])
  for _ in' '*6:h=sin(h@R+q[4]+g)
  u=h@q[5:].T;e=exp(-u[:,:,:1].clip(0)/12);o=o*e+(1-e)/(1+exp(-u[:,:,1:]))
 return o*(1+c@[.07,-.05,.26])