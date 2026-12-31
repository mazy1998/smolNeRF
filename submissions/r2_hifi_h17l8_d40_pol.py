from numpy import*
y,x=mgrid[-50:50,-50:50]
q=r_[*rb"m|OZ865IPy<~Jf~##RL[QZPvB;DIXbGLU`UM\YXPrD>EBWZJRU`\LZlGGcOSI9TLLaT[VE@;EaX@R`UaEaU.JOAf_8YPVC;>XKFDGJ?VVA0J8<iSEGcIV>Fl^KcPL>@WJL`q<Haoc8Hb[Jac1>KCMB7cPII_aV/LDVh@IBiF@m@b\LZV\<_JF`K\MH4GPYnjID[>5GMA<X)-<^L<GVMQ+POA9T1V[:[KD0WXJQ^93?RhXR=OO`oRJDD\l7bG<J3k7QEF@_GKOD4MV]O@OJmGahP@q@\KUNGWNdTaeiND^YjImY`VGCYSKF7R?WBH<B<j;<N@[S:GH4Fk^N>8QEP=LLGPcMV@RJGZ_8K>DtX<gIovT@ehlTBNWcI_U8I`>+WBXKGG\K9Z]`U?[KUYRnVec90^U>hVA>M_7bHMHXiM\C=E]IZBMOE^ZhRnN="].reshape(26,17)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X.T[0]=abs(X.T[0]);h=g=sin(X@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[3,-2,6]/50)