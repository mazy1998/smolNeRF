from numpy import*
y,x=mgrid[-50:50,-50:50]
q=frombuffer(rb"FRBU?cB7WTGCCWXDQO[NI:CAXS3M]TF]NYFAIKNfFSs*JPEi&XN+Btikr>]5G7t[IA[osXXF\35KckBgm[BhqzEOvp~bS+[B@_eCYIY^~#`X~l)#/|5#p`@_6v>#hXEW9v_#XLe)",'B').reshape(17,8)/35-2.3
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@q[1:4]*2+q[0])
  for _ in' '*7:h=sin(h@q[5:13]+q[4]+g)
  u=h@q[13:].T;e=exp(-u[:,:,:1].clip(0)/12);o=o*e+(1-e)/(1+exp(-u[:,:,1:]))
 return o*(1+c@[.06,-.07,.15])