from numpy import*
y,x=mgrid[-50:50,-50:50]
q=frombuffer(rb"T[EF@PRH_OSCVMTGc=PLN3?FYV]?ESxU^L`j^NKCM<V\F+EL5p7@37/kJtCUV@DVrPBNo`rNYGY:)9eJ1aYFQJd^0Neghum/ED>ht,g<FEQLWlm\::R[AIohCQ@J2C=vTu#~~#.xf#?`/}.Rqd'Ce5|?PaP7?qKno@",'B').reshape(18,9)/35-2.3
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@q[1:4]*2+q[0])
  for _ in' '*6:h=sin(h@q[5:14]+q[4]+g)
  u=h@q[14:].T;e=exp(-u[:,:,:1].clip(0)/12);o=o*e+(1-e)/(1+exp(-u[:,:,1:]))
 return o*(1+c@[.07,-.06,.23])