from numpy import*
y,x=mgrid[-50:50,-50:50]
q=r_[*rb"zl~~Q[z#JB<#uBC_g<WdVDV]3dQTJSaBO[CWTaUEZ_3`JYLOdDH[EXXL]L]Z>P=kMEdR7\FTR]UUOOMS?^SOTdALLJ`9B_6V7_VPOWU4YV[amTNGD=CTaZ=gX[V'0JsO_MjA[R<mHb<F#;nGKN??WBBc[Z\YROIOORTNa^\e>U=@TFZB6fHR\Ea]AOOGD@_OfgJGnIZOXngI\bTW-E/QjKQHC[VeKccUUT[SA:OQ?_UJ_[jO;aMQ5;FI_NN\eaJ\CO@QOU\\ph[J:W_JLWHkF9M@[9QS\AQORLOCcF^LDK^\NQA^nrD:B\;iNQeGH]_qL=OOSYMYfDE@ZSPO57<qsPUb\GT\dKj_IeOK^JVBnRUX?T?GNGDSfLC@CNIVQVRdX5HYOMUIRGRD<T]`BZ8E]=ee^WCE>@`A?R5F^bvFDKEOZ_1J@gINE:GKU]2WR]p^`WF;VBXPAMVO;KSZXZBhVFB=[TAcQYODi]R>co"].reshape(27,18)/35-2.3
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X.T[0]=abs(X.T[0]);h=g=sin(X@q[5:8]*2+q[4])
  for _ in' '*7:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/8);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[3,-2,6]/50)