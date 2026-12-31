from numpy import*
y,x=mgrid[-50:50,-50:50]+.5
q=r_[*rb"Qb2U*~~7/#nLN#4#[#*~~SYP[?K8CNNAh]_?UWTNNBT\PVCO?EOLDe^c:TWXMQES_KLQ^SBJKZZak8PUY]_PJhWe_XV[L5QU_F'KWLOSHH^:?LXLoWROE1D?COWOFTdE]OVr,CH?UD=BDKuUQXJULC@a_ISXzbR\/^Q@A]SI_Xe@HIE_VPE^]c`n[qtY>SFQ^YKFYfgO?YI?HjTAE4MDNCOOXRudFQIJRaACa9B<<H<HJ:JcJ\OULaZ]K>CfOSM4>LN^FcIZDL9M>ISG_6NcYfO>LJ?\1>NRRZaELF]WU4W6MCBJNS`?GIlSbH_LOVSVKB^^CRWUMGc:>QN[VL\dEaEAYTeR;XDW/QGE@eNCEOj:=6TRlTTGR[JDC<a=:fAMa[^?^M`ZLlLESX^TDRM~LCU<R_>LX`J<QRNN_IG_]JPKZ\iLFa9C>eX>T_gj]TIeRPa^T7QH[5PLWRUJ\E;EU`jV<JE9WPF=UaVs_[IXdXb\C;^KNI[GTdT@[OZ?YO8e_HVUK`U3O[STjPGQIETBGIICaa_LIOC`<2CFW=x?^b6RKfJSYP]BC3@[2RhI7>AN][E['CSESJBDa0_XdISST[D^?JDgg=bGRZUOiAVD]Q?RXCMf<PKZ@@"].reshape(30,21)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  h=g=sin((c+d*t)@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[.033,-.037,.093])