from numpy import*
y,x=mgrid[-50:50,-50:50]+.5
q=r_[*rb"#[Es~rDPTMW??p^1WFIPA@l\1WK<=F>\N,QZHKCSQVRHPJSJLFdP]VYQEJEAUMd0AexKbOZkAWFFPc=S]G\^ROMS>9CZiBIXh^KcN_A:XbW9PUHEffa3G_]ekM?RGAXaIYKSSg@hMZ[2;T`HMdaCI9\OJL`KcX_e9S"].reshape(18,9)/27-3
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=y*0
 for t in r_[5.3:2.8:32j]:
  h=g=sin((c+d*t)@q[5:8]+q[4])
  for k in range(9):h=sin(h@(q[9:].T if k&1 else q[9:])+q[8]+g)
  a,*b=(1/(1+exp(h@q[:4].T))).T;o=o+(b-o)*a
 return o.T*(1+c@[.038,-.039,.092])