from numpy import*
y,x=mgrid[-50:50,-50:50]+.5
q=r_[*rb"~jI#J#+j_3~Kra<Z[=jm\IG_#:X=]Z?`rgFIa(4G7]OGMn~@?`D4DYN]9]ZSk>jnOPYDBTPQXVUQOBPIKZb<YTdNTPX_DDKWe;D<<8eS9/VSYbn^Ye9K;TZb<aI<CZWG^@UVQflP?gP^pTIS9B}w#-D>CR,]XFS*4KI:;YbJV$S?=GYIg6Wc)SPPNC]AR1@FAVBN_IZSd<\I_ujsS7Gd?K6<FV]h:m4KK@3KBIVFK,^yEcc8`UV_BKTh_ZUNG:WhmFF<CA[FCOi<>1^Ds\XRAeXMb:<n5L"].reshape(22,13)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  h=g=sin((c+d*t)@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[.035,-.042,.13])