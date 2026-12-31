from numpy import*
y,x=mgrid[-50:50,-50:50]
q=frombuffer(rb"SP`K]LQ<XRN:\FLHDLNQUT??JTSTIVID7G8Oce9@W\UhKVu?>KIdDIE)Fa`USIV2/N]j@BgvT[Z9T#?C_\SVRIHZRYVCMNTBW8SC\SA]`LVRseHHSZid_@c>MJO:TIBCOANWV\CF_ZJJZUK57SGAFZF_VgcB@[]XfZAaUE@FL@JUDQjQVAGaP`bQ@<b6H/*=PX\BUAS;HL7?HO=TMW^?\P'eONa@VSS\gIX>G]uTNX>ICWRFUMDXDXHY_RKAUI]G:CWATgXQ=^ILCb<aWdT=SNA]MPKO`;RLKHJBhNCDF_JBDQZdjRabj]TJ2V7IcAAU[T=cVaB_HWDUMPK?cCeO:ZT[K?LfXX3NLEM`@Gi^UaQAbblZN^KAi[U\cmZcKIYfFm\j=KQhSgTRQSGQ8;=WKh`:MJIeH9ELXc[lj:NbNn\]WzG=@@FXgWE]_Q>fZ=jUIaQSaRAGHXT\MHZib<YFD[BkWOFGRDT;88N`=PDPBH^[`NJZSR@7##e#`~f5##M~|le##zG~@RONHWIQ\8X`_CknJWzlESOSMVIUV;X^V@gnJ]tmLUN^TSJVP=RY@9[nNveg",'B').reshape(29,20)/35-2.3
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@q[1:4]*2+q[0])
  for _ in' '*6:h=sin(h@q[5:25]+q[4]+g)
  u=h@q[25:].T;e=exp(-u[:,:,:1].clip(0)/12);o=o*e+(1-e)/(1+exp(-u[:,:,1:]))
 return o*(1+c@[.06,-.04,.12])