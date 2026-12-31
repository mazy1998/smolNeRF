from numpy import*
y,x=mgrid[-50:50,-50:50]+.5
q=r_[*rb"Q`1W)~~82#nMN#6#\#(~~RZPZ<I7ANO@h^_?UXTMOAT^PVAN?DOMDe_c9TWXLQETaLLO]RBKLZ[`l8PUY\_PJhWe_XU[L5QU_F'KWLOSIH^:?LXLoWROE1D?COWOFTdE]OVr,CH?UD=BDKuUQXJULC@a_ISXzbR\/^Q@A]SI_Xe@HID_WPE^]c`m[rtY=SFQ_ZKFYfgO>ZI@IiTAE3MDNBOOXRvdGQIJRaACa9B;=I<HL:IcK\OVLaZ\L?CfORL4?LO_FcI[DK9L?ISG_6NbZfO>LJ?\1>NQQZaDLE]WV4W6NCBKNS`>GIlRaH_KOVRVLB^]CRVUMFc:>QN\VL\dEaEAYUeS;XEX.QFF@eNCEOj9=6URlSTGQ[IDB;b=:fAMa[^?_M`ZLlKESX]TERM~LDT<R_>LY`K<QRNM`IG_\JPL[\iLFa9D?eW>T_fj^TIeROa^T7QG[5PMWRUJ\E;ET`jW<JE:VPE<VaVt_[JYdXb\C;^JNIZGTdT@ZOZ?YP8e^HVSL`U2O[SUjOHPIETCHIICaa^LIPC`<2CFW<w>^b6RKfJSYP]BC2@[2RhI5>BP\\E['CSESJBEa0_XeISST[D^?JDgg=bHQZVOiAVC]S@QXCLf<OKZ@@"].reshape(30,21)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  h=g=sin((c+d*t)@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[.033,-.037,.093])