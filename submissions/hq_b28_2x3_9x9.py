from numpy import*
a=r_[*rb"""<@QIRTL6R?VRO`]O@<RVV=IeYHNR_c_AFPGTSP[WT[IQWr:=C^\PMLQMN\f~6=mKG]`bWJ^SQK\PCBR[;G[d -LTNeSWX<_@SIHU`U?PAfD5Og`hj]W=[[x9gN]*F8GWWh7MTWIM</sS@URV\b]QgG^Xk/[OQ?\!nLbbZ,}Q=0EIM7;%>:dMEWP5Q`AB@RY49*naQQIYGp1PAXSFQMA_ZGKPIfJT;]X[fU2eeQD]oGTP?UXIIlZNiI=P[4V- IIL~KMO~ILN\OOORSRMtKHAEMMNgIJO!EIN~RRQVLNM KLM~UQJ]MMN KKN~JLPCRPNsNML EHM~USP"CDI(FJN LMM7VSO1MMOHXWX KLN~UTP LIE3iJ#kPI>5\=6J?6MW%G1KI.8[4`3&6ESQ-H\9IR/fmi!]7ge%\0c4C?FHIF0>h"8!"pofQ]^0F?8O:lAXpH3l.JgPPVZG#m"YO+\8#+eg/8.-F\H"Uj_L9*0?n=K5G2U'UhR6.Og/`RS!`6nM#)PHORDC6Yk)c65:b\pAU3U*-N[I<%]'p;UPZ>4M\Gj.;MF-A>? 9GF.'#PM"8T5cU0U$JSK[j=T;c_g_`^F%6]I@OjOph=CVMA612E1WQc45oY@57&;UGPSFhh63HVgBS2>.miLh9>W:%0kiSDRSm?a6[C.l7K;W7YpmhYHG&']%21pFSBI76[RoQ>Dd?I3Rh&ihJh(e;V=/-)P;6\h=HV-O?TZ$J1;,V*9ePE5HDV^DPJOL@8h8_/&kH8>%SAcQ-=A%hWA]Y2DSSh$lFjI<;8Q43VE:#%A;f N4V$#=O:U"TVJ=?*Dh&hLR7'_T!c#@=>HQDLV%RGjEKEXBYM_)Q/Lm(LmRS;P8:hE!loG]M\5V\Uf1= mI 9NL2p?GjMIpTY6`5\NHIJ&<8"]"Wk8C;hUB0:-mg%LM8&8S<#iYl^,1@_iJi%KZDIfkk!2!,J>(D;h''k6GWL]<67'X;_YooF4kTFpaQY`( pH]MU/F= :dQ_p,Rjk+?)VKAOK@TD#-lGO"R#k.k%>%BCLoHk&eS6?[%#C'T#c&gkk/l2lJM)hA<lOQ[7<^A(Pd$Ci".Q>$&45eT,DPDh+@?ophp&RVO^loXlJ[ <?8O@Y.,>NpO#g70^j!k)-TneNOU(R"(%"""].astype('B')-32
I=[(v.astype('f')/47-1)*s for v,s in zip(split(a[:368],[84,168,196,224,252,364]),[5.653,7.566,1.298,.8652,.9254,2.441,2.808])]
A=I[0].reshape(3,28);B=I[1].reshape(3,28);bi=I[2];Wo=I[5].reshape(28,4);bo=I[6];bs=I[3:5]
u=a[368:];U=stack([u//9,u%9],-1).ravel()[:1568].reshape(2,28,28).astype('f')
W=[(U[k]/4-1)*s for k,s in enumerate([.4766,.4487])]
i,j=meshgrid(arange(100),arange(100))
D=stack([(i-49.5),(49.5-j)],-1).astype('f')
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