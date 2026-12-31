from numpy import*
y,x=mgrid[-50:50,-50:50]
q=frombuffer(rb"SP`K^KQ<XRN:\FLGDLNQVU??JUSTIVIC7G8Pce9@X\VhKVu?>KIdDIE)Fa`USIV2/N]j@BgvT[Z9T#?C_\SVSIHZRYVCMNTBW8SC\RA]_LUQseHHSZhd_@c>MIO:TIBDN@NWV\CF_ZJJ[VK57TG@FZF^VfcB@[\XfZA`UE@FK@IUDPjQVBG`P`bQ@<b5G/*=OX\BUAS;HM8>HN>TLV^?\O'eNNa@USS\gIX>F\uTMX>ICWRFTLEXDXGY_RKAUI\H:CXATgYQ=_ILCb<aWcT=SNA]MOKO`;RKJHIBhNCDF`JBDQZdiQabj]SK2V7IcAAU\T<cWaA^HVDTLPK?cCeO;ZT[K?KfYY3NLDM_@Fh^UaQ@bblZN^L@i[V[cm[bKHXfFl\i=KPhSgSSQSGQ7;>WJh`9MJIdH:ELYc[lk;NbOn\]WyF>?@GXgXE]_Q>fY>jTHaPSaRAGHWT\MHYjb<YEE[BkWOFGRFS;88N`>PCOBH][`MJZSR@7##g#b~f7##M~~jf%#wI~BSMNHXIR[8X_^CimLWwjFSOSLWIUV;X^WAemM\slNSN]SSJVP?TY@9\mPwcg",'B').reshape(29,20)/35-2.3
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@q[1:4]*2+q[0])
  for _ in' '*6:h=sin(h@q[5:25]+q[4]+g)
  u=h@q[25:].T;e=exp(-u[:,:,:1].clip(0)/12);o=o*e+(1-e)/(1+exp(-u[:,:,1:]))
 return o*(1+c@[.06,-.04,.12])