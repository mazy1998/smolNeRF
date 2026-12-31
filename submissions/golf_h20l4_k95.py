from numpy import*
y,x=mgrid[-50:50,-50:50]
a=frombuffer(rb"""Q_KQKN@PWLHJWQQJOYAPSc87E_TlRZF?-=GMcg9<VfK[MTd0<LKe>L@(Di[ZPIV%-EhZ>JexQQl<V*2ESDXR`[SRGR[UJCVNT9TOPC=7Y_QBZ\I.[^ta\6DN>iU8FMD:Y?[LV\/KVb8S]_NG=\?BT]ESCZZ5FZOORKDC=>:KL0@BEFP@NQRV]S`]<7ZD45=7F^X2^:QWI\59ENJn:PNL^N=UEEXAG@ccUiM;C_]cJUCKVAAMES@4=dLTNZ@HQVEZ0PZFN`KO-@Y@>FDXjf_KC3@UTVFE^@TA>cPFUM;I;UKFM^FXWLHDWHGR8G<!ZQ-SV7A\[a<kJ[BWJSH4YVU7<LBRR<W[[L8L[DN_=[cHJL5Ga^WVk60DbX5WTpTLMFi?FaaR@SJ`KRN_D_:M=@@_KXh*@G>hBI>KaWcfdNoJOdirPPJL3A=_fIOUgI<rSIV{Eh[WyKLOF2JiJ.TY\@Y@>YJMXM9JX<`<@HJW5[?XZ2T^Q]DZOSFOHLF<)GGNdQPMB[Z]vQQL5YWP2FDFUYXM@LJE`IKR.LLS WVViSRQXa\Q[WWS)VSR_WUNFUUXyONNCHIJNGHGcBt""",'u1')-32
q=a/47-1;A=q[:80].reshape(4,20)*2.54;B=q[80:500].reshape(21,20)*1.4;W=q[500:584].reshape(21,4)*2.24;S=q[584:587]*.136
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0;T=1
 for t in r_[2.84:5.33:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@A[1:]+A[0])
  for _ in[0]*4:h=sin(h@B[1:]+B[0]+g)
  q=h@W[1:]+W[0];e=exp(-q[:,:,:1].clip(0)*.08);o+=T*(1-e)/(1+exp(-q[:,:,1:]));T*=e
 return o*(1+c@S)
