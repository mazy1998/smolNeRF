from numpy import*
x=0
for c in rb"""#AHid /;zslrbo[B{Ho b|B18K(>\v]7S6D;~a~G/cb2p$Ulo/e<o$"ru+t23+-`h6|qXK,|Te>b"-eIqX<sjz49DG)9KxQmp !Q|{Q>KhTBgwi7ey#Szc*zLRZXVfW;7G\Lqy*_z8o]%]i#-ws_/poGy&EsDt..;>Q-PyCo]?sX**74xkP)9dRCM\ArMBz Jqwp8d@C<^d;F%O?A;{M;k0zmRArJw:20nM~Aj(HpFH^"t_1Pn9h~4Y!G[=Bt1#*2G">L'cisGj|;"KvA~I\1D~Oj['Eb,6Ra0"RkM{iH?n!4{X>ge=55:u^e@$QcXx[Fk@h+JA'`H<94^<pd9l| ) jU\B-xq-EqAU/}GTp`#oWm^=f;!=DWLv0'O+J? <m;3&nYG+ "?E;8CTm~G`eJO'[VGnr`~dbtF<XZrx t`FqiWdt$ab7#oqj `4g:pBPqIiv$H%T@?pFF"qEEK=Kf@|I&q?L;4DU;aW!&lW4)'M^Yoh5d"JL&v =\L\P|7)V`MMT$sG"qM*OH.I14|n-(kO[DAohW%Ew\Z6,]xJXaKE{o_qZ&t}160mWcc-xa[s r)a{sXk$H";~6|)*Hyder[>HUInb/.]!bITBf;[SVTy'iH+Ong,B{~t64HrX~u5Q$-6m r*~%C54d0\,jT}zqkq%'c9K!8IPmOMWk+6\AKaV$;.5yZGM/OJIq(>+VDW,z:w$Vfhdg+>|q@v{TB*7~a#32{OL)"=*6Jkw|r]3 :GT/*B.Pv7~PK)@HC=mSq;rZi64]i$#h8aUG7}j=tb/|&AJ+hd_mI;'q(i*MpS6,Wl"f}#Essgg2FX>7%281[mA5qRRhB,x3Qy{(Q6-c;/u7N)DnWXgI6MN/ wEgG@rhSS2DvNX&DPu(Suu'wtagWQp2oC(4~kI"Pxg6>|xF'co6!^GvkzBAN\<R;l/2b"4.'vmJ0v~oA:9:*PEZ'{|/eFHJA|C'z(5RK2CC2|9;:t0>"jS\r2}xvNZvHNR+nglu!{?LHEHrmVp17qnB(la~PZZBF*vJ43MPtZ~8E|V -K'K ,mi`_=Nn);a"LI''JLPx5FH)`[AlVzi:uI0Zh9]PHW(-"FI@wo(rRph7\gBiZ5az^lO)\WUdiS,EKp#0bNfjT[uSz*ho)Q=Vy'KI.!L|.V8wX?7b0&#sF*r{2^?l:[^lRb6jp;"}~|OYa[ZkV,~}yl3icF}Yw7MT)|C(B;C/{d0}V=gF'(Fo^mBWx`Km)uK'duKr2p*N_Y6lYwwfaj6u8G`r#$pB1KOxy(k>8nC,.It&ZUrca^e5^e\_C\v5WHt4_8~Xd(ZR{9%!D^qiA5n4KQ}&4q_^pAi`0b(d0Hk.t2y*3GhV<_;'<w3H"=KR(G\q(<p%=qWHCnGkW(BA<Fu\Xq-27&6tc}\yM_pboC;)]0-Lg+R-rQ_n(z{+,7Q+l+;Ezz""":x=x*95+c-32
v=[]
for k in[925]*204+[95]*240+[49]*1036:v+=[x%k];x//=k
v=array(v)
I=(v[:204]/462-1)*repeat([15.9,2.939,.7795,1.629],[120,40,40,4])
B=((v[204:444]/47-1)*repeat([.543,.944,1.79,.578],[40,40,40,120])).reshape(-1,40)
i=arange(4800);W=((v[444:][(i*7919+104729)%1036]/24-1)*.8286*((i*2654435761>>16&1)*2-1)).reshape(3,40,40)
x,y=mgrid[-49.5:50,-49.5:50];D=c_[y.ravel(),-x.ravel()]
b=array([[-.68,-1.2,-.62],[.68,1.2,1.06]])
def r(p,f):
 *R,c=p[:3].T;d=c_[D/f,D[:,:1]*0-1]@R
 t=(b[:,None]-c)/d;n=t.min(0).max(-1).clip(2.3,5.8);e=t.max(0).min(-1).clip(n,5.8);o=0;u=1
 for k in r_[63.5:0:-1]/64:
  g=sin((c+d*(n+(e-n)*k)[:,None])@I[:120].reshape(3,40)+I[120:160])
  h=sin(sin(sin(g@W[0]+B[0])@W[1]+B[1]+g)@W[2]+B[2]+g)
  v=1+exp((-5.052*(h@I[160:200]+I[200])).clip(-50,50));E=fmin(1,v/u)[:,None];u=v;o=o*E+(1-E)/(1+exp(-(h@B[3:].T+I[201:])))
 return o.reshape(100,100,3)*(1+c@[.0174,-.0212,.0316])