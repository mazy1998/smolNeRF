from numpy import*
y,x=mgrid[-50:50,-50:50]+.5
q=r_[*rb"#c(K#Gx$~W>s(p[sH#v>ElJ]BVFTYL[W6:rP\S>FkI_BNG^YJYY>=pH\RFHc@^A:IrSSRZMQm5JLMC/Md>L;IQ\QRAMhQLUN[8DLUE`OaIOGF>RaYFIU[M^GNbE>OGV>D=EKkaTKFUF8LZcKH]pOM[FVZHaIYTE]9CeIWJRPMc@TDYQ>l[6VBJ=cGKSUY1OgR;:WT=?;H@MGWB^TZeAOfYIMW<b@3VJSLV[5MlYWPRea`mM?CO=;:=LBgQ6h7NETP8@XO9Z=R[Ehe;UQ:j;WHhV\`QI>fhgGCAGJXI\RTG=B]=Y]TROMG\>9Ao95nUP5k<WEYHiYjfIbBT[\bN^cCR.QKBNY?D?<fP?@S]`\RFYjZSM9UP3gFOMOEF]\_F_JJAR\[L?U<X<XG8kQ7J[eJGGW8GbIGqVcM:JSrb]NNE;X[BPYabWQCd]TWNgA[FUSjHZNXSV?=MT\__CF^K]GB9I]a]NbPYSYmIM?[]B?8:ggU7]d>BcSKg_5WJBiNG>IJPcN9QaUHV<JbLeoN;KH"].reshape(28,19)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  h=g=sin((c+d*t)@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[.036,-.042,.107])