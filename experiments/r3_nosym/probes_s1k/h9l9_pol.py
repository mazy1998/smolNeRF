from numpy import*
y,x=mgrid[-50:50,-50:50]+.5
q=r_[*rb"#E~<p#J%Q<4\#~W#S{89W#~W#Uv%6K3~\#Xb;JKMa[GFSUgEBHT[ZGVGLAFHWW]3O_qXUB_jNRUPXON_RFl^eTTf;IKacCK[fPOgM\;A=Z`P\^QGQ\cGRTfu_KB]D;pk8_LP=X3RSUT4Eb]NB]a;R-V<0JJAhCbTJA"].reshape(18,9)/27-3
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=y*0
 for t in r_[5.3:2.8:32j]:
  h=g=sin((c+d*t)@q[5:8]+q[4])
  for _ in' '*9:h=sin(h@q[9:]+q[8]+g)
  a,*b=(1/(1+exp(h@q[:4].T))).T;o=o+(b-o)*a
 return o.T*(1+c@[.045,-.041,.097])