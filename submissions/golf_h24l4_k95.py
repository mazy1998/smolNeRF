from numpy import*
y,x=mgrid[-50:50,-50:50]
a=frombuffer(rb"""QHPHRMJYJXCYRNYPLWQEVSRSP]4<;^SfLL<J5F>Oap7ATcBcFSn)?PEe9?05Ft[]SBP4:=k`?Usv[Se5[7%=]^CadIOV`u(DNAJBO[LHL[AG;XFTVYG\_P>bakb`CAtOG^[;\GSJYLHmZR93c_C4TfAL2P0<PJCk;nZ7@]Q[cb>\/AOEE<EOIIe.H3g`ChkF2EcGFV67ZfeBV7GOER@3JL>^6PW]eJ1WE0VIIEXQ^]PS*Z[dBH@B9PHEQ>F<DXJ\fYBGUXCUb-V=SgRV4b0V\TZdVm_HTD:S[WXIN!p2J[9Rg7HJ+RQB8YSfTAD]Xe1E8S7;dNLMS=IXNR>N4;=G_H`EFSc6PeULTA_HSWFQWOPe8PE`gAQ?Oe_GMVB2ac>]mMYiJ@c^IXMc3PDfTcW9QW9E8/Fb\YZ+QHKkG.7=gbs]xFY^Z{nc>gUE?C)ahF4oPsEaJBYZ<bKFUK0D-BKm\L;NBON:TTE=VFQ5O:V9(3+X(f7_B,e]`SG`DaEgDbN;ISm;*PnaiF:S:d/[F>8TO[jlv?AFUAi?C8[l2TNie@eH@N=Y6JM\@@eLOL]@+E^@SJ]lM=>IEQKYLXP8KoB<P\B4uQLBZcVIMFXW6dGC]NTbPOBcH3VZSG1M[;URP_Z2?d\W)oRf2XEXHM_XTH[IaQZ`W\lT>Z_3B6iLBLE_kDmC;2DHNPYD@xRlFKD8:LKGlKLNOGIKFQOI^XWV=QNF6YYUCOS_gHGIPQQKg]^[{ROGoOOJFLKK?WVWFTSP@JMPR\ZRiQRM-ZWMcZZX?IJK\NLJ*LMObCx""",'u1')-32
q=a/47-1;A=q[:96].reshape(4,24)*2.49;B=q[96:696].reshape(25,24)*1.13;W=q[696:796].reshape(25,4)*2.2;S=q[796:799]*.142
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0;T=1
 for t in r_[2.84:5.33:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@A[1:]+A[0])
  for _ in[0]*4:h=sin(h@B[1:]+B[0]+g)
  q=h@W[1:]+W[0];e=exp(-q[:,:,:1].clip(0)*.08);o+=T*(1-e)/(1+exp(-q[:,:,1:]));T*=e
 return o*(1+c@S)
