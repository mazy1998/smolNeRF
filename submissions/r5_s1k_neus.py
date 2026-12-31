from numpy import*
y,x=mgrid[-50:50,-50:50]+.5
q=r_[*rb"8j6Zjw{([3~W*5P-\0Jo~EEAaK.];NRJNIPK;V>^KPKAIZF;Z:OSROPPG<T9]FUSAZJPYS6RWfV]RG8P-]H^TOEF]EVb/=WKo^^vVNWLCLb>AOYOi[LMC@EMYY_BCZqQdRQjC?J=VDEN@Ir\ZS=UG9GmbCUbvRT`?N2:JQU>HQH`J`m1[`cl@2AS@4BngaG6KP:URnQKKbMH1kSIEOa=DK^?TG]\IOIWF]SNW;4a?LMIKA<c@FOG_cXlICUZQ=R9M@lNGo;MGQBAMXUDJ,<fS^PJSR7uDb[_R`QH:9ZdUDNN@BfET7bI=D[>YKX]JIROJBJe>g`V`;]?ISFTP[Rf[WN8XfQZV`:l4OU>E[J7Q?cI=FlfW__DdeX9PEQY6dDGUJG=`W`>OFPKR^WQE^@bK?TKMQJ[aZLT5YH_a7CYJVSMWY[UZ]P84\fAJLa\[KNZODU[SGQD[MkXLHgFWN6JfaW[AFSFeME:W[N\Y\WTXcoIaDJVJ;EE[fWRSdXTkK>ZPTZEHhP>?aKGaSH[dY>Q>JVE\TK=Q\RHCFLOXAXKWM>bF`jMifUAN.ZO;LhV:6EWrTGX6=SBODJJQTi]eKTTNZI_ZME]bO[SYcFQeB]JNKDI`MPjZMOX9I"].reshape(30,21)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o,u=0,2
 for t in r_[5.3:2.8:32j]:
  h=g=sin((c+d*t)@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;v=tanh(a+1)+1;e=minimum(1,(u+1e-4)/(v+1e-4));u=v;o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[.016,-.024,.039])