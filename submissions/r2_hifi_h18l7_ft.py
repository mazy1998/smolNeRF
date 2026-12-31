from numpy import*
y,x=mgrid[-50:50,-50:50]
q=r_[*rb"~p~~N`~#M<7#wBCdj4XdV@W`1dPSIScAP\DWVaUBZa2aIXJOfCH[EX[NZK^\=S<hLAfS5\DWS^UUOOLR>]SMRd@LLJ_9C`7V9^XOOVU4ZV[bmSNGF<DSbY=gX[V'/KsN^Mj?[R<lHc;F#;lGLM??XBCd[\]ZTOHONRTPa]\e=V>@VF\B7fIQ\D`^APOFA@_NfiJGlI[QZogJ]cUV-F.RkKQHE[VdKddUUT[SA:OQ?_VK]]iN9aLP4<EJ^NN[fbJ\DO?QPT[\og\K;V_LLWJjF:MA[:OR\AQNRMNCcF^MCK_\NQA]nqD9C]:hNReGG^]rK<OPSYMYeED@YQQP37<ssQT`]HV]eJj_JdOK_IUBoQXX?U>GOGDSgLC@DLJVRXReX7HXQMUIPGRC>T[`DZ7E_=gd^WBF>?`A=S4G^avGDKEQ[_1J@fKNF;FKV\2WS\n_aWF:UCWOALWO<IT[YX@hWFC>[U@bRYNFi\Q=ao"].reshape(27,18)/35-2.3
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X.T[0]=abs(X.T[0]);h=g=sin(X@q[5:8]*2+q[4])
  for _ in' '*7:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/8);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[3,-2,6]/50)