from numpy import*
y,x=mgrid[-50:50,-50:50]
q=frombuffer(rb"MOOGWOV\JPLT>D]VDJT];TJV_a3>J_W[S`MQ46@Oas3G[oPiLRb9GRMe>C,#8l]YZ=V=C?]\GO]~ZSj(MD/BafBY^QQO^p4?`UKaBWZXQMaCPS?MENLCbUGWP`ShdLPD>\^;fKSI^?WPHPI?]c9]deAD5;U@QNHN=^X,[S>GG^=b>STG`*QNIJiAPFJ`]adIBD]J8I26Q[JCV@66BSA@OKKWCP_PeM0TEKQ9G:qX`NQGAYYl5Z?==E:SRWUW'cOaZZGDRJ^c:PlGMU`WBV1VN:ZYMv_DNO@SXXVXc=eE_DDTZAHLLO8TC_ReU?FM__TEDQC5WFPCG4<[R[>XHTEPPBFX_5g;H_GVX=_X\F@XM>^gKOR[GBWY]^LRVK:Jh^7Kd``bL@aQ=eZ]COI\N_^^KTKVOJ?ejYT>AGM_AO@5PiR\dMUY`kXONbNNJILVcFQWSTGV]Ht^R^HOdJENKP?VMGYfY=^HLk>DQNP?VMN*E;BbAWD\NEeQmIPUOWL6<GT?\]aHHKSjYO^HDgGINBDaNk[^F7MSYDXY=GkaEac^^9]aFTB^JNQ`LKVV\Q=LLJk<GMdf;EPUORAOALR6FfKRL\=JaLSFKYWd9BK_DZTQYb`WO8AZG<gP>;:_JWRb^gNE9Z^XKa^UAZKV]D_NFXDMiKYieY^CK[[2JHiH=EVYTAdKQC=O1QHP@hAW#<~.~#=+r~/i#[~,d^t~#~#8WUgPCEGLVHNjOZN>KF_KdYME^SaMDDDJYJOmQZMAMH^J^MREwXLNMDLHbMXhXXJOQH_DN9TI",'B').reshape(33,24)/35-2.3
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@q[1:4]*2+q[0])
  for _ in' '*5:h=sin(h@q[5:29]+q[4]+g)
  u=h@q[29:].T;e=exp(-u[:,:,:1].clip(0)/12);o=o*e+(1-e)/(1+exp(-u[:,:,1:]))
 return o*(1+c@[.05,-.04,.1])