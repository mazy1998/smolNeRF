from numpy import*
y,x=mgrid[-50:50,-50:50]
q=r_[*rb"##e#`~f5##M~|le##zG~aORSYJXPEiIAB^63WJ'5\NRNTKXLKfICKa:3WD-4ULSCMNWKQdOHahF3S+<:SP`K]LQ<XRN:\FLHDLNQUT??JTSTIVID7G8Oce9@W\UhKVu?>KIdDIE)Fa`USIV2/N]j@BgvT[Z9T#?C_\SVRIHZRYVCMNTBW8SC\SA]`LVRseHHSZid_@c>MJO:TIBCOANWV\CF_ZJJZUK57SGAFZF_VgcB@[]XfZAaUE@FL@JUDQjQVAGaP`bQ@<b6H/*=PX\BUAS;HL7?HO=TMW^?\P'eONa@VSS\gIX>G]uTNX>ICWRFUMDXDXHY_RKAUI]G:CWATgXQ=^ILCb<aWdT=SNA]MPKO`;RLKHJBhNCDF_JBDQZdjRabj]TJ2V7IcAAU[T=cVaB_HWDUMPK?cCeO:ZT[K?LfXX3NLEM`@Gi^UaQAbblZN^KAi[U\cmZcKIYfFm\j=KQhSgTRQSGQ8;=WKh`:MJIeH9ELXc[lj:NbNn\]WzG=@@FXgWE]_Q>fZ=jUIaQSaRAGHXT\MHZib<YFD[BkWOFGRDT;88N`=PDPBH^[`NJZSR@7"].reshape(29,20)/35-2.3
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X.T[0]=abs(X.T[0]);h=g=sin(X@q[5:8]*2+q[4])
  for _ in' '*6:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/12);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[3,-2,6]/50)