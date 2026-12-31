from numpy import*
y,x=mgrid[-50:50,-50:50]+.5
q=r_[*rb"~Ed/k-pRL@Z~$_W0M@RbWM[{\Vgnv<3JDQ_UPcxVRbiv7HH\;RNRflI?RRo,=Q`[D_F]QYH]/n@RZAKWP\ZFONXBBULQXQHY[HYTUVAFIHXIB@I<^VbVBXAD;XAVU[>_DYJ:^H\kmMQlWVUVo2YUleZ[;\B4]^8USNTOFh^ddMS`MN7kg?RHR>CG]KPNid$LDPbT;>R1L9J18KS;RWSVWWQes?K6WQLP:@?EYO6LRI@=7J+WV<[I]d?`LCWA?cB;6pSZLIDAdbm@=CO;]#RbjU6IrIc_\Y=SCVUACO-GcgKIa+;L1Q^NPT]e?K[Jm[]]-\*<B3S\aH_9a:F2i_tZKFYdP>U;fIFq4NN^>.bh"].reshape(24,15)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  h=g=sin((c+d*t)@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[.037,-.038,.118])