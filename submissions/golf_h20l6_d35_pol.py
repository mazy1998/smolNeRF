from numpy import*
y,x=mgrid[-50:50,-50:50]
q=frombuffer(rb"SP`K]LQ<XRN:\FLGDLNQVU??JTSTIVID7G8Pce9@W\UhKVu?>KIdDIE)Fa`USIV2/N]j@BgwT[Z9T#?C_\SVSIHZRYVCMNTBW8SC\RA]`LVRteIHSZid_@c>MJO:TIBCO@NWV\CF_ZJIZUK57TGBEZF_VgcB@[\XfZAaUE@FK@JUDQjQVAGaP`bQ@<b6G/*=PX\BUAS;IM8?HO>TMW^@\O'eONa@VSS\gIX>G]uTNX>ICWRFUMDXDXHY_RKAUI]G:CW@TgXQ=^ILCb<aWdT=SNA]MOKO`;RLJHJBhNCDF_JBDPZdiRabj]SJ3V7IcAAU\T<cVaB^HVDTMPK?cCeO:ZT[L?LfYY3NLEM`@Fi^UaQ@bblZN^KAi[V\cm[cKHXfFl\i=KPhSgTRQSGQ8;=WJh`:MJIeH:ELXc[lj;NaNn\]WzG=@@FXgXE]_Q>fY>jUIaQSaRAGHXT\MHYib<YFDZBkWOGGRDT;88N`=PCOBH][`MJZSR@7##f#b~d5##N~~ke$#yI~AQNNGXIQ\8W__CjlKVylFSOSLWIUV:X]V@flL\tlNSN]SSKUQ>RY@9[nPvdg",'B').reshape(29,20)/35-2.3
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@q[1:4]*2+q[0])
  for _ in' '*6:h=sin(h@q[5:25]+q[4]+g)
  u=h@q[25:].T;e=exp(-u[:,:,:1].clip(0)/12);o=o*e+(1-e)/(1+exp(-u[:,:,1:]))
 return o*(1+c@[.06,-.04,.12])