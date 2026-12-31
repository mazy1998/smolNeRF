from numpy import*
y,x=mgrid[-50:50,-50:50]
q=r_[*rb"7GbY#Ym~RC5,Z5VW_T:bahQCb;NP0MDZ[UGh`hQE_@MQ4LD\MSjw[iQPWN6SDEL\QJO]Y]@PHOIMB3:JF`XPQYT@RJ]aGJ?]WFMLFY5ObFNVU\8G9UDYPW:M_iNMZoTUOIWDfSMBLh^Z@[NaR8XcDCoWSFDK1A\cO?VAY\RO[{>]BwTdsL>\X?7;>UUUX8hI8FLNNiSsb`QLUB^^DKYbLINFXQW<SoUWCDMTs4;4SKYCK7SGR7@UZfb@F][i_5OJMcJ_abNXbJNc]J]VN\d`BIoP^YFQ`T3Jmk4FX]D.-i@U\P8ZC`<@MXP:U^^k]EVhDTSHAT<XD\fc;BM.JCBPJDSIeI[[3ma@R>gQN>LMJCPe`hkmCBHFV2ZNR1SYjHEpc:`:>X:Q:KAZTg8M"].reshape(25,16)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X.T[0]=abs(X.T[0]);h=g=sin(X@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[3,-2,6]/50)