from numpy import*
y,x=mgrid[-50:50,-50:50]
q=frombuffer(rb"OkH<ZWT9BLUXKI?^IiUYDJ.IKO\p?G\j@[FPZ?1M?^KPJZW_IJQl>K=8J}eqpM:Q5Cmj>Hf]jf]AWLEU[T%XbXMcOu0@Qjqv[E<15~y6d]E3R#Pij_)CpN%<llBR&M@@AICdEhUAFC_V{_H_?NX?=F4R#u~#~:K~#8IYP#O-%#)-HUL+N5+)F#DKDd?O58",'B').reshape(19,10)/35-2.3
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@q[1:4]*2+q[0])
  for _ in' '*5:h=sin(h@q[5:15]+q[4]+g)
  u=h@q[15:].T;e=exp(-u[:,:,:1].clip(0)/12);o=o*e+(1-e)/(1+exp(-u[:,:,1:]))
 return o*(1+c@[.06,-.06,.2])