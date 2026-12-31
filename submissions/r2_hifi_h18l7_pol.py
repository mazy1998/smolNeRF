from numpy import*
y,x=mgrid[-50:50,-50:50]
q=r_[*rb"{n~~T[y#JC9#yAA_c9ZfVDV^1eSUISbAQ^?WXcVEX_3aLYLMdCI]CXYM_K[[?Q?jMBdR6]ETR]UUOOMS?^SOTdALLJ_9B_6V8_VPOWU4YV[amTNGD=CTaZ=gX[V'0JsO_MjA[R<mHb<F#;nGKO??WBBc[Z\YRPIONRTO`^\e>U=@UFYB6fHR]Ea]BMNGC@`NfgJFnHZOWngI\bSW,D/PjLQHC[VfKbbUUT[SA:OQ?_UJ_[iN;aMR4:FI`ON\eaK\DO@ROU\\phZJ:W_KLWHkF9MAZ9PR\APORKOCdF^LCL^[OQA]nrE9C[:iNQeHH]_qL>NOSYMYfDD@YSPO57<qsPUb\GT\dKj_IeOK^JVBoRUW?T?GNGDSfKC@CNIVPVQeX5HYOMUIRGRD;T]_AZ7E]=de_WCE??`A?P5F_bvFCKEPZ_1J@gHNF:GJU]1YR\p__WE;VBXPAMVP<KSZXZAhWFB=[TAcQYNBi]R>co"].reshape(27,18)/35-2.3
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X.T[0]=abs(X.T[0]);h=g=sin(X@q[5:8]*2+q[4])
  for _ in' '*7:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/8);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[3,-2,6]/50)