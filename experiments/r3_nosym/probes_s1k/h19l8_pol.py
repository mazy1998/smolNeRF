from numpy import*
y,x=mgrid[-50:50,-50:50]+.5
q=r_[*rb"#d'L#Ez#~U>u(r]rH$w=CmJ^AXFTZL]W48sQ\S>EkH_BOG]XJZX<<qI\SGGc?]@:IqSSSYLPn6IMMC/Md>L;IQ\QRAMhQLUN[8DLUE`OaIOGF>RaYFIU[M^GNbE>OGV>D=EKkaTKFUF8LZcKH]pOM[FVZHbJYTE]9CeIWJRPLcATDYQ=l[6VAJ<cFJSVY1OgR;:WT=?;H@MHWB_TZeAOeYIMW<c@2VJTKV[5MlYWPReaanM?CO><9=LBhQ7h7NETP8@XO;Z=R[Ehd<VQ:j;WHhV\`QI>ghhGBAGJXI\QTF<B]=Y^TROMG\>8Bo96mUP5l<XEYHiYjgIbCT\\bO_cCR.QKBNY?D?=fP?@S]_[QFYkZSM9TP3gFOMNDG\]_F_JIAR[[L@U<W=XG8kQ7J[eJGGW8GcIGrWcM9ISra]OND;X[BPYbbWQCd\TWNf@[FVRjHZOXSV?<NT\_^CF^J]GB8I\`]OaPZSYnIM@[]B?8;hgU7]c>AcSJg_4WJBiMG>IJPcN9QaUHV<JbLdoL<JH"].reshape(28,19)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  h=g=sin((c+d*t)@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[.036,-.042,.107])