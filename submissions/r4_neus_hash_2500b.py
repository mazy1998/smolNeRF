from numpy import*
a=r_[*rb"""<4/Le:^WQF"CXbDW<^R<CgDU5\[X,=XuJK^4`)4Kd9n;Na*oD?xC=bU^KV&mNuBJ'+Vw-=J>FE`]-2KYCVseK Ubw_:~!f$LI`?\fu=(jHIS1BTGvN;zJKxmM98@I`]f\aT\L/|,$9@G(DZ*J\vO<c_u`HwJA$<qGzl>(\dnc/?JizON,[lY>YR9A@N@c~i"b:;ZF.Zw^U$\AVETTAZ9/(|IN-w858Zfj7(v,I*:M,jh-J~_71t:M],.CT?qEY~swmO3dRV\Z%qIyDQQy5U$JG3a]dE".8efpOHMLC&)~R'/?OfC2Tx(PJA-G12?<sT+qX?d_'PQ_]_}9?F/P8'iKX45xFOG4!N?whLIdUA"V,%2Mz,Z1,z9C|\*kx&?xZKFK%r5L-61%C'5q,%Q^=YJ,SQh[mHXfI_v<SEp`DG:9|_$y;4F~fz@v%QpLn?6Gcl9`VtAg@{Es"HOjG%X[UX=~@CX"JNs@YK`TSkU\IhFW|[Jh?aWcu@W:Oa;: D2QeGWMQJJC9X<V1WROMGK^L PHsG=^KEEMCLKCIO*k}{>]gcZbPVt4oRWME>+#OG)v4[86Kt`H\X,b/vQT+&-LNMr7(G-[jVSov[bpxowDq&& cAr%WedJ#SIP2H'K|XB0supvS?*M?'/:'BPrt/)7vnOF5xq.FH;NFv5L$iU]bDDoj@cC)tI>MB~Z(bVbUdw|4Fq)kVkl6?"bJ=IbTTCfw,b{PK{OK@[2K1w$2X=Nv~A:DeYX|2_%kR8=_e[-#L#'\cadxP#(pJ&0K~k+q!~.hHcguA@=FQ''9HVf1mGQ*h#%48Fh8,<JLz$zg`*/}gP8?Yq$SMA];H]C,eB6,[{$;+:8&zqK!?G1_\NXDM%DE[tT~~V2wrz-5ai?<c$Qb@9!aHB:~]iI}cx662|wSEWD8|*S0TfYA+tJT"<}R@^J:C-:/'n90?8gKTFO<pP<e]FPYoFT_0"60XV1Bu`aPURgpO NM%O:c>QAfF%<F0S7q\[k==PogJ%L L$2\FRSTfX=2au=GMkY9&(T{&/>)Bq+;lRhINGk}Wgo+9y8+Hr{NkoM<+);%][]GcbxYp:1%+k8wM[?c`J?Uo*tmg"B}TZKd!i;)A37HjFRE_Ox(HI;o<[Ffq3KWc$ifVv(/=`{\SN[QV%dVgC-$H;4r);VCZF(zO;q5A}cFq~>TZ4.``|??M2@,;WL$[m `&e_Z4"\%_.:2iHk'J5HRKxI~\p {"""]-32
v=a[:438].reshape(-1,3)@[9025,95,1];I=(c_[v//925,v%925].ravel()[:292]/462-1)*repeat([15.82,3.556,.7074,1.358],[108,36,144,4]);B=((a[438:546]/47-1)*repeat([.554,.847,1.99],36)).reshape(-1,36).astype('f');I=I.astype('f')
v=a[546:].reshape(-1,6)@(95**arange(5,-1,-1));S=((v[:,None]//(49**arange(6,-1,-1)))%49).ravel()[:798]
i_=arange(3888);W=((S[(i_*7919+104729)%798]/24-1)*.812*((i_*2654435761>>16&1)*2-1)).reshape(3,36,36).astype('f')
i,j=mgrid[:100,:100];D=c_[j.ravel()-49.5,49.5-i.ravel()].astype('f')
bm=array([-.68,-1.2,-.62],'f');bx=array([.68,1.2,1.06],'f')
def r(p,f):
 q=p.astype('f')[:3];c=q[:,3];d=c_[D/f,D[:,:1]*0-1]@q[:,:3].T
 u=(bm-c)/d;v=(bx-c)/d;n=minimum(u,v).max(-1).clip(2.3);e=maximum(u,v).min(-1).clip(None,5.8);m=e>n;o=D[:,[0,0,0]]*0
 if m.any():
  d=d[m];n=n[m];X=(c+d[:,None]*(n[:,None]+(arange(64)+.5)*(e[m]-n)[:,None]/64)[:,:,None]).reshape(-1,3)
  g=sin(X@I[:108].reshape(3,36)+I[108:144])
  h=sin(sin(sin(g@W[0]+B[0])@W[1]+B[1]+g)@W[2]+B[2]+g)
  z=h@I[144:288].reshape(36,4)+I[288:292];f_=.5+.5*tanh(2.913*z[:,0].reshape(-1,64));y_=(f_-c_[f_[:,1:],f_[:,:1]*0+1]).clip(0)/(f_+1e-5);w=-diff(cumprod(1-y_,-1),1,-1,1);o[m]=(w[:,:,None]/(1+exp(-z[:,1:].reshape(-1,64,3)))).sum(1)
 return o.reshape(100,100,3)