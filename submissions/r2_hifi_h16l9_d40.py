from numpy import*
y,x=mgrid[-50:50,-50:50]
q=r_[*rb"T#BI#~8T4I#:B;;/@XXGP8viQbI\BSR_<NSDP8peR_HbDXS]33OAJDRNSWKlD]\Q:@@D[SLe<_F\AcL2G^`F_McSBC>U\Xac3IUKLX\JgHOH3KMCNP[RFaM*gRfn@E[iE_TFLGZF_[]S_E_KMOTFROQT.C\Fj6uLBi\GmHOgGNQB]MUBEZ5WR@aLj=wf?>\aVFHaQ\<_<oJN;aBN[JdZ96JN[ZcpQ[\=]JXPh7^EaXJW8DYOW@T?]kPEcT?^iQDTLTAQUO><DLO?VnE7MQfST6V[[eXV]>9]HDRFH1W7?lVL/FPAP^_@OHJVNg6K7YZi?39r_TGgLQ=WQTSb\Y_^MXnUSIcJ`Xh`C?ZI6SdpAI_[BGE2G6\@SR^f7?YWK`PLZcMeh2L5@_jaRTC<"].reshape(25,16)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X.T[0]=abs(X.T[0]);h=g=sin(X@q[5:8]*3+q[4])
  for _ in' '*9:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[3,-2,6]/50)