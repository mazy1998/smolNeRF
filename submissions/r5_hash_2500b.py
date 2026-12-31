from numpy import*
a=r_[*rb"""56mIh0`R~H~fX1iT5LR<kk~O0)`[=HX~|Iv`ao^Jb o!:fSwAiCDJ.TehY7ZO*(Kw:W+o:sgFY._l0Km%Wl4J1ab3k:M3g:4G+(]8d:RZH66.N[Gv:8/-JEsO*7@"q`3I_m:Jye)`o=,[@mRImdI|0^s.J$XAK3ssWk(GX51d2NJC&VL!V9.=&,DefOt3~hZ^a<cwv\K@Ugz?QQUVn[En07>EzqK&%>&:7PT++ZLcj]JgL^Ma77\eBLyd5/@JjIV|+Ke B9xT! DX%~j&Xuwj]DnO[aB$4F_LbeCa>4?3@@`~3TSXWr928desXhOvV;q9>]E~W<[T]Nsj?c,;%HIk_AOXFMMKCYbOKIP[?MCC0a7aw\k-K?W@%X8 7eZD>6@r(Q6J@CZ*Jp81]5{a>6dSZOZ4B9}E@`jnX>bn1A2IB?W*Ff7>a7qbE:_RROZ=GBmIB[dgY>SaD ;WNIN'CSAWk:@ZVDVWTQ[NNSZM;OZPXAFKo":|XFh$qUpX@6deRBbD;}:E"jvxJF=Q8XvP|uhrO_db=O9Kr&`|cT^r]eK]D>@5r]K0>>J8JBtUsX`V}P$F:e|inKd:C`(Kqdsr%QCSW$LH3no_|I[u}2ZA%>'" Ma::`@5cFn!=^22;/)E#TtqP[cVp~&JLUw?*VbWNkrBzlaFtL'R NqXY nzO;WRid~\-`oL+Th}r}e??gU)I=BhdH<DJy,FpI~rCW:Q*dJnfOTPXOuH:d7u/L*y)trM}<&K~ItjcbkUSF(wJOkeS)>S<jM>oL9 iMF@ocv}oU(k]0YID(m)!9](?@\=escH(I]4cArPgJRK<=._gbuV\J/]\Km\Jrv\80xD._H7wpoA>aKQ1_0@3p,Bq)pKSB_:<$3DL+AzEhGY? aG~G^*UV2nJ=3TANL@SVU5g>#S@8p3#hUnICdPSB1qFFK{g%:5\=8lrD6mM<t3+'~?09}#D5L9iw6GXD3GfXv>YkB["S(veG*H^Eqb|VJ{TX)V_3SC;1#, -+R|_@F>D5FZbATLn3irJ84(H!RyZjRv?<^*XpoG@7NQH;B/mz8?CKphVQ$bU}A(s/?wX5[WwgFV4UxeKn`MrDOljUESfX,$?OB{JwX,_v%?!zj'[17rFF"O`5AH')e3;x{@'/5,2%+B\>7TAi4>89 B*%u'+&39)n2Z?CKmmx_oRp~~J;>+D}"de>8VJWj*esI[s~pGL.@Ae)V<1RVoa"hmt2w1Dq7]Rs<1}OKu2fVk@]nq>#"""]-32
v=a[:276].reshape(-1,3)@[9025,95,1];I=(c_[v//925,v%925].ravel()[:184]/462-1)*repeat([14.76,4.062,1.033,1.367],[108,36,36,4]);B=((a[276:492]/47-1)*repeat([.638,.855,1.59,.582],[36,36,36,108])).reshape(-1,36).astype('f');I=I.astype('f')
v=a[492:].reshape(-1,6)@(95**arange(5,-1,-1));S=((v[:,None]//(49**arange(6,-1,-1)))%49).ravel()[:882]
j=arange(1296);W=array([((S[((j*7919+104729*(l+1))%1296)%294+l*294]/24-1)*.9188*((j*2654435761+l*40503>>16&1)*2-1)).reshape(36,36)for l in range(3)],'f')
x,y=mgrid[-49.5:50,-49.5:50];D=c_[y.ravel(),-x.ravel()].astype('f')
b=array([[-.68,-1.2,-.62],[.68,1.2,1.06]],'f')
def r(p,f):
 *R,c=p.astype('f')[:3].T;d=c_[D/f,D[:,:1]*0-1]@R
 t=(b[:,None]-c)/d;n=t.min(0).max(-1).clip(2.3);e=t.max(0).min(-1).clip(None,5.8);m=e>n;o=D[:,[0,0,0]]*0
 if m.any():
  d=d[m];n=n[m];X=(c+d[:,None]*(n[:,None]+(arange(64)+.5)*(e[m]-n)[:,None]/64)[:,:,None]).reshape(-1,3)
  g=sin(X@I[:108].reshape(3,36)+I[108:144])
  h=sin(sin(sin(g@W[0]+B[0])@W[1]+B[1]+g)@W[2]+B[2]+g)
  f_=.5+.5*tanh(2.668*(h@I[144:180]+I[180]).reshape(-1,64));y_=(f_-c_[f_[:,1:],f_[:,:1]*0+1]).clip(0)/(f_+1e-5);w=-diff(cumprod(1-y_,-1),1,-1,1);o[m]=(w[:,:,None]/(1+exp(-(h@B[3:6].T+I[181:184]).reshape(-1,64,3)))).sum(1)
 return o.reshape(100,100,3)