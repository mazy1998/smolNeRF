from numpy import*
y,x=mgrid[-50:50,-50:50]
q=r_[*rb"9Fc[#Wm~RE6+Z4WX^S9`dkODd8MO1ODZ[SHhbkPF`?MQ5LE\LQjx\kQQXN7QFDL\QJO]Y]@PHOIMB3:JF`XPQYT@RJ]aGJ?]WFMLFY5ObFNVU\8G9UDYPW:M_iNMZoTUNIWEfTMALg^Z@ZNaQ8YcEBpWSGDK2B\cO>VBZ\RN\{>]BwSdsL>\X?7:=UUVX8hH8FMNOiTub`SLUB_^DLYcLHNFXQW<RnUVCDMUs5;4RLYDL7RGR7@UZfb@F][i^5NJMcK`abNXbKNc]J]VN[daBHoQ^ZGRaU3Jmk4FX]E.-h@U\P8ZCb=?MXQ:V^^k^EWhDUSH@T=YC]fd<BK.ICBPIDSGdIZ[3ma@Q>gPO?LMJCPf`hknCBIFV2ZMS0SYkGEpe9`:=Y;R:JAYTh8M"].reshape(25,16)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X.T[0]=abs(X.T[0]);h=g=sin(X@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[3,-2,6]/50)