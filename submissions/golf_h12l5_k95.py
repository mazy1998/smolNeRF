from numpy import*
y,x=mgrid[-50:50,-50:50]
a=frombuffer(rb"""ILSORXTQVPUDZaEAA_V_H\=H-D;JYf4HUvBoFLx;><(r=<?BM_WT[L\>L[?Z>aW\MBY@=0^[SFgrTOcQL<C=dO(`[SiIUMFKQl_fIH\R>ae-J81@[8V^kVG3fUQC^_RZ5F5EM^8_<nOGNQXR^K9[0MX@X/WRC^YIO[SNij{FCDSIC88BHQ]>]2MBQD32HC=T3:\>WX7NJSeD>LHGbPPMEIJPBPPQ:XUNINNOPJII;QPObJJDSOON9RQMUXVP DEPbAw""",'u1')-32
q=a/47-1;A=q[:48].reshape(4,12)*2.56;B=q[48:204].reshape(13,12)*1.5;W=q[204:256].reshape(13,4)*4.43;S=q[256:259]*.142
def r(p,f):
 c=p[:3,3];d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=0;T=1
 for t in r_[2.84:5.33:32j]:
  X=c+d*t;X[:,:,0]=abs(X[:,:,0]);h=g=sin(X@A[1:]+A[0])
  for _ in[0]*5:h=sin(h@B[1:]+B[0]+g)
  q=h@W[1:]+W[0];e=exp(-q[:,:,:1].clip(0)*.08);o+=T*(1-e)/(1+exp(-q[:,:,1:]));T*=e
 return o*(1+c@S)
