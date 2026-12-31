from numpy import*
a=r_[*rb"""6%rI-&cYaJ?QTv+X\GRYlhFg5yY[3^[|_J!P`<QI.uo*2d2)BXME} X!,[vrMsAM.$U&v>%\Esn]#=MTMU6qIsT`iH:~&eowG>*]%'<&MI8M;=%JM/A~+N'gNO!BN7_~we-=K7I-~0<!0OnFm)ASZP !RI_ZBcsC:sP*&ZAsi@uX2rRjXAVLZiJb6z@.SJkwUYvrq(~jUS1+#qTU"~yryV_mW9|J3wTzvK6)&0jSQUN%sU>v[))2#!MWfV_'rs%Gg/^i0/BGO;qb{J`1VA%+[PBE,F]9dXwYVeL3/,J!zX6;~gXG:YLME~^PNI43%cKcv\f*AC<5pQ1vOk\bjGhRHB7UW)MJE=N[ [GZ^DI<J?bEX\TU)E5V>]lEH@M_Z<`e7<^)BN F?SMJ,STFJRODZMFM^DTx[EIOYD0O8RQXJV=@('VU5DWIAv&jUR8[RQ[R?^FY.MQ?]T[FS<)_geCG0-VX2HPDCu/cTP<\MOYSE]FQ4IQAYVYMQA1[jkWTFLXX7P/?C~9[`>?b;L[TYZ?@BIRHMZT[THLWdu>%CTP<FLyASjCL<W|"H"kN|xJ55<A4Ip$oD@[tgk%*O-d_W0F2n4{xITXgcPS0@-flO[ n$KX5vAAtTiU5O~T}X~{#O[ l`%VC^tiuD~0/vTg,(/\2\ #-D4ZQmR=a?G0u6;J#>DP>VN9DeDF=<pMi@ki03s7|~gjLL=Ge/8TiA$\;Yv4@tTDg/ u OT eDOH7| .5Q*b)rGC8#MmkMu\'V\Dt+}f>G!#Uxm8#;_76[pP'-XK_z(yzRS"-:iKqr[%3=zmav+8?g.{9O[5-uhKx0~AtFNHR9mOTb{IlGspt{sKdAW0cWuv~]j=;v&J2M&rl\p]uVjrB1A}}%|X9kj91B[/>0=_]NK.VDeEo%|mR3K2aIqaxFuXC]#jMZUj;!4MH^3B!TWL!m'6"V4;L<96"=}?t+vE&TvDXi'F:_}_mMr${sqR*?Q{cWa":v3BTBW0BSU~\?1Q6-}O*f.:V%SKQywTGZ=eKAdOlt~<uKo0UT(MvI9HNAKU,5\HV^[V)HI)<LpJ $^U}[~#fn%DX^Wz#[U2~=B_0*kHsM`\>{ QM**MfX[[1r'J]~m@@ZD/l7eoCizh<Re-mDB?<9}RDe1p7wHS=jl"FKv+czoFGod=eS6Z@XuTH{/G&H)tIkkX`Oo!{>|Vy<QVTpm"2ZH,1ttY^5]7]R}O_J;Z(q/`GJ4BD]>S9`TOoA!j84NOLFO_}J)nl?yKd2`Z~VcJKY\Tb-#s|@zU|SHM\?"u>]=Ej7&JZuFt}DmL\(T[sG@+(Kx{_S!Q.g_z7FN~\)3D{%%1p6>W\, X5ZZ8IX/R3p!:9HqzHBpFElhPgi_72R}bFo&K\H-=N6. Y \9YG(^|FG<)(m^8uS{cn"a j4S3C12\\EM+p3?97'?(C-;1gL"""]-32
v=a[:306].reshape(-1,3)@[9025,95,1];I=(c_[v//925,v%925].ravel()[:204]/462-1)*repeat([15.9,2.939,.7795,1.629],[120,40,40,4]);B=((a[306:546]/47-1)*repeat([.543,.944,1.79,.578],[40,40,40,120])).reshape(-1,40).astype('f');I=I.astype('f')
v=a[546:].reshape(-1,6)@(95**arange(5,-1,-1));S=((v[:,None]//(49**arange(6,-1,-1)))%49).ravel()[:1036]
i_=arange(4800);W=((S[(i_*7919+104729)%1036]/24-1)*.8286*((i_*2654435761>>16&1)*2-1)).reshape(3,40,40).astype('f')
x,y=mgrid[-49.5:50,-49.5:50];D=c_[y.ravel(),-x.ravel()].astype('f')
b=array([[-.68,-1.2,-.62],[.68,1.2,1.06]],'f')
def r(p,f):
 *R,c=p.astype('f')[:3].T;d=c_[D/f,D[:,:1]*0-1]@R
 t=(b[:,None]-c)/d;n=t.min(0).max(-1).clip(2.3,5.8);e=t.max(0).min(-1).clip(n,5.8);o=0;u=2.00002
 for k in r_[63.5:0:-1]/64:
  g=sin((c+d*(n+(e-n)*k)[:,None])@I[:120].reshape(3,40)+I[120:160])
  h=sin(sin(sin(g@W[0]+B[0])@W[1]+B[1]+g)@W[2]+B[2]+g)
  v=tanh(2.526*(h@I[160:200]+I[200]))+1.00002;E=minimum(1,u/v)[:,None];u=v;o=o*E+(1-E)/(1+exp(-(h@B[3:6].T+I[201:204])))
 return o.reshape(100,100,3)*(1+c@[.0174,-.0212,.0316])