from numpy import*
y,x=mgrid[-50:50,-50:50]
q=frombuffer(rb"OkH=YWT9BLUXKI?^IhUYDJ.IKO\p?G\jA[GPY@1M?^KQJZW`IJQl>I=8K|eqpM:R5Cmk>Gf]jf]AWLFU[T&WcWMcPu0@Qiqv[E;15~y6e\E3R#Qjj_)CpM%;llBQ&M@@@JCdEiUAFC_V{_G_?NX?=G3Q#s~#~:I~#8IYP#O/%#(+IWN*O6)(G#ENEeAP48",'B').reshape(19,10)/35-2.3
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@q[1:4]*2+q[0])
  for _ in' '*5:h=sin(h@q[5:15]+q[4]+g)
  u=h@q[15:].T;e=exp(-u[:,:,:1].clip(0)/12);o=o*e+(1-e)/(1+exp(-u[:,:,1:]))
 return o*(1+c@[.06,-.06,.2])