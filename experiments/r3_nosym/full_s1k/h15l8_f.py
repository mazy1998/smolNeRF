from numpy import*
y,x=mgrid[-50:50,-50:50]+.5
q=r_[*rb"~Fd0i/mSM?Z~#_V0L@TaUL[x]Wfmu<3IES]SNcvWSbhu9GF[;QNRfjJ?SRn*=Q`[E_F]QYH]/n@RZAKWP\ZFONXBBULQXQHY[HYTUVAFIHXIB@I<^VbVBXAD<XAVU[>_EXJ:^H\jmNQlWWUVp2ZUleZ\;\B5^^8WSNTOGh]deMS`MN8kg?SHR?CG]KPNid%MDObU<>R1L8J17KT;QWSUWUQes?K7VQLQ;@?EXP6MPI@=7J+WU<ZI]dA`LDWA@cB;7oRZLJDBdal@>CO;]#RajT6IsIb_\Y<SDVVADP/HcgLJa+:L1Q^NPT]e?K\Jl[^]-\*<B3S\aH_9a9H2i_sZKFYcP>T;fIFq4NN^>-ch"].reshape(24,15)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  h=g=sin((c+d*t)@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[.037,-.038,.118])