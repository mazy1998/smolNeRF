from numpy import*
a=r_[*rb"""<@PKSVK4R?TRNa^O?<RWW=IeYHMR`d^BEPGTSO\VUZIPWq:<C^\PMLRML[g~7=mJH]`bYJ^TQK\ODBQZ;G\d 0MTNcSWW>]@SIHU_TAPBdE7Oe_eh\V>[Zt;eN\-H:GVWf9NTUKM>2pSBVQU[a\QeG\Xg1[OP@Z%lL``Y/zQC-IKM1: :7jLBZP5Pd=A<T\36*pcQJGbCv N6WL@NK=la=C]HwAT*k^ZlJ;flKG`w;XW:X^HDw]AmRCLa1^ 4LLMsKMObKLNUPPPQRQN[MLJLNNNZKLO<JLO~NNNRMMN3LMNjRPLTMMN0NMOjLNPHPOO^NNM5JLMxRRP=JJL?ILN5NNNDSQODOOOPTST6LMNsQQN NKFDD`=RS>L_NVKORGEDEZUMGANLUHM<GU9T>;UNE;aN_MR=TF[VNCOZDF>=QHPO=UYWK:POKYUCWNNQT=T^`aS_C5<XU<Q]l\]@UYRA^^WGHKfJRNKNPJUQDC`KKs=@EEZ6A;Jjife`WRQYe\h=^RBFDB]QDGhaSO[XD^nPQBK`RBLQZT`XMMLW9UIJN9MeUB?WKWEFHUXGX;N@>]\_a?VI\>VBOKFVaQO6IRh]A[ALaEZE:@\CSd^H>M[BMOICEZc>]Tgi7TVDN=YVBbg;WZ;UWUU:=_>ENfUR96K?3QEKRWFWSN;NdDLVJ`NC;YSIKEHC_XGZZc`IVV`J=Tj>?<UYBcTYXQC6S\_;]coE:TnTMYMKOJDU<\[VKfL@YJ:W=PECNPTQOJK= EXOMKFBX5Y@KUFP?5BGXUVFIdKSa?dKo;PPUU]F[YTg<NDT]B2_Sc>Zd]1_?UgTG:TBOT^KNKUM?iCTCfei6MHJaX;P*M_>LBhB.Y?DfZAUR\KGDBF_`[MKWCJGW8`L0WkFDNFX]KCr=i>DMJ@SNT>[jNZWZGCHJCTbR^GQph<GbLKV?E_4SB[jNd@MUR5YKTYsNMUXFLOYQMjDS\SHSLcK4ZEFS^Ieq^Vf@TJKTRJ<Y<]S\:ZDAFh^fMFS\J_MQEVHNWSUNa^TRGGO;^VJOUQA>XTd(/U_C^/PYg;8bXYO8W=FCF[<KE<VSCBAMVY^'GGPMU7AOW?QLR]QT;URYCaI=@GZ:CBB`XYTKMEINONT7Y1ViN4RHNUYAPaJTES^<JV^6FW3_pCHHAWIM1XUVGX]PXN8M;GKV8Uc0]=IVa`OFG7R:XQYYm34OcOVJ|@M`I@D0D]UTAND<[3Q;Jj>L5VM\I:bQ30S?CCZ94N?IN@TECiOZ3AQZ`4RYK5EL=<P7l1;[l0OcTNBQ4g_8Tc$C`X5?MXECBKMYZLP4P_a1(MVYFHeFU>J^V<XGH^\GO4e<C.WT<`RokS7nSmbT[TOVH<]HJY6c]7L;!>nJeaPPW_Z4Z^=I^.\`Ywb_=mNE<7fTSM4:?][<MeM8jrOPPFdBS1P^rlWfQ?FOa?HHUbM>T]RVIN,^EDIQ*9`d9FVJiCH^HeG:l4\tFa<`?m>EVZaf:VUqR-MY7[AUK^N:@PbLTIhQPj;]EmRSe7f>T[c@4RXf]QU4PJZ`nIgE9E?.%AABY`OC/hN6L:i=4[?^aI?KKB`;Pef[P=JF<T9\Y@I7aGaMj]c^H@F?gV\XM?il]CWRRM]:9i35_kPEW[K5Ju>[MAM>:5@ncY^Ma3hwDIWToAgK9JEUE8[2NeEhPCJXLSSdVH7L:JaNICU;2CN[,FjC:UaO>MPJ)KS`HdNgg_OVhK5\gRJQFJIRiO;H1FLb1aSa'B`M3WXbeOaKFVkT>;iSW[Z@A:l6L\AAjKKHWOQZK\J9VcFX9aSP`Y1UMkmD0BCYWPGG:N1bLDJK`TWb9JZ1UOR%b6@FPOMRobifp*kd:ZUUY%V>QehRc[[KlUN\XP84@>BJE[[<CXTEBU=JCGUBcrPL8Ebd=eBWfncB9C]E5.>PS]bY\\XAOHTh7^OS B+g+W"""].astype('B')-32
I=[(v.astype('f')/47-1)*s for v,s in zip(split(a[:368],[84,168,196,224,252,364]),[5.619,8.212,1.186,.5104,.7105,6.584,3.153])]
A=I[0].reshape(3,28);B=I[1].reshape(3,28);bi=I[2];Wo=I[5].reshape(28,4);bo=I[6];bs=I[3:5]
U=a[368:].reshape(2,28,28).astype('f')
W=[(U[k]/47-1)*s for k,s in enumerate([1.098,.9558])]
i,j=mgrid[:100,:100]
D=stack([j-49.5,49.5-i],-1).astype('f')
bm=array([-.68,-1.2,-.62],'f');bx=array([.68,1.2,1.06],'f');ct=array([0,0,.22],'f');rd=array([.68,1.2,.84],'f')
def r(p,f):
 q=p.astype('f')[:3];c=q[:,3];dr=(concatenate([D/f,-ones((100,100,1),'f')],-1)@q[:,:3].T).reshape(-1,3)
 iv=1/where(abs(dr)>1e-8,dr,1e-8);t1=(bm-c)*iv;t2=(bx-c)*iv
 tn=maximum(minimum(t1,t2).max(-1),2.3);tf=minimum(maximum(t1,t2).min(-1),5.8);m=tf>tn
 o=zeros((10000,3),'f')
 if m.any():
  dr=dr[m];tn=tn[m];tf=tf[m];N=64;u=(arange(N,dtype='f')+.5)/N
  t=tn[:,None]+u*(tf-tn)[:,None];dt=((tf-tn)/N)*linalg.norm(dr,2,-1)
  X=((c+dr[:,None]*t[:,:,None]-ct)/rd).reshape(-1,3)
  h=g=sin(X@A+abs(X)@B+bi)
  for k in range(2):
   for _ in' '*3:h=sin(h@W[k]+bs[k]+g)
  z=h@Wo+bo;s=logaddexp(0,z[:,0]).reshape(-1,N);cl=1/(1+exp(-z[:,1:].reshape(-1,N,3)))
  w=-diff(exp(-cumsum(s*dt[:,None],-1)),1,-1,1);o[m]=(w[:,:,None]*cl).sum(1)
 return o.reshape(100,100,3)