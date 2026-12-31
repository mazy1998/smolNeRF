from numpy import*
y,x=mgrid[-50:50,-50:50]
q=r_[*rb"l~N[:67IMw;~Kg~#%RL\RYRtB:DHVaGKV_SM]ZWRqD=EAWZIQV^\K[lFHdPQI9TLM`VZVE@;EaX@Q`UaEaU.JOAf_8YPVC;=XKFDGJ?VVA0J8<iSEGcIV>Fl^KcPL>@WJL`q<Haoc8Hb[Jac1>KCMB6dPJI_aV/LDVh@IBjF@m@a\LZV\=^JF`K\MH4HPYniID\>4HMA<X)-;^L<GVMR+POA9T1V[;]KD0WYJQ^94?RhXR<OO_oRJCE\m8bG<K3k8QFF@^GKOE4MV^N@OKmGahP@q@\LUNGVNdUaehND]ZjImXaVGCYRKF8R?WAH<C<j;;N@ZS;GH4Fk^N>8REQ=LMGPcMV@RJGZ_7J>EtZ<fJovT?ehlTBOWcJ_U8I`>+WBXKFG\K9Z]`U?\LUYSnVeb90^V>hU@>M^7bGMHXhL[B=E]IZCMPE_ZgRnO="].reshape(26,17)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X.T[0]=abs(X.T[0]);h=g=sin(X@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[3,-2,6]/50)