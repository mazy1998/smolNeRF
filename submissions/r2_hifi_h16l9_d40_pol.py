from numpy import*
y,x=mgrid[-50:50,-50:50]
q=r_[*rb"V#AH#~8V3G#9C:9/@W[HM8xkO`H\?TS`<MTCN9qfP\HbBYT^32P@HEROQULmD]\R:@@D[SLf<_F\AcL2G^`F_NcSBC>U\Xac3IUKLX\JgHOH3KMCNP[RFaM*gRfn@E[iE_TFLG[F_[]T_E_KMOTFRPQT.D[Fj6uLBi\GmGOgGNRB]MUBEZ5XRAbLj=wf?>]aWEHaQ]<_=nJN:aBO[JdY:6JN[ZdpQ[[<\JXPh7^E`XJW7DYOWAU?]lPEcT?^iQDULTAQUO><DKO?VnE7MQeST5W[ZeXV]>8]HDQFH1W7?lVL/FPBP^_@OHJWNg6L7YZh?39r^TGgMP>WPTSc\Y_^MXnUTIcJ`Xi`C?ZI6SeqAI_[BGE1H5\@SS^f7?ZWL_QLZcMeh2L5@_j`RTC<"].reshape(25,16)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X.T[0]=abs(X.T[0]);h=g=sin(X@q[5:8]*3+q[4])
  for _ in' '*9:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[3,-2,6]/50)