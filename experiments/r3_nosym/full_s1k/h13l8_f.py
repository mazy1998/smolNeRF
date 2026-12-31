from numpy import*
y,x=mgrid[-50:50,-50:50]+.5
q=r_[*rb"~iL#I#+i`3~Jr_>Y[>gn]HG_#:W=\YA_sgEIa*5G7^PHMo~@?`G6DZN]9]ZSk>inOPYDBTPQXVUQOBPIKZb<YTdNTPX_DDKWe;D<<8eS:/WSYbn_Ye9K;SZb;`J<CYWG^AVVRflP?fQ]pSIR7C~w#-D=CR-]XFS*5KI:;YbJV$S?=GYIg6Xd)RPPNB]AR1@F@VBO_HZSd<\I_titS7Ge?K7<FV\g;m4KL@4KBJUFK+^yEdb8_UU_BLTh_ZUOG;WgkFG<CB[FCPi<>0^Ct[WRAeYMb9<o5L"].reshape(22,13)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  h=g=sin((c+d*t)@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[.035,-.042,.13])