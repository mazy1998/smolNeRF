from numpy import*
a=r_[*rb"""<[FLR4Z9_N@-S&+Q^mM24Svk<>d]-8UGKEP`_W\H,2s)NWD8BuOFNP[YKVj[IN}IC#SS)ay`Nvw].x8\U[HX-^nJ%xBN/BNGKGCGP'I{tWmELV"7QYfV9N9HdbIT+|M?aPR`Q^xSw_E#'CXfL;fN/z[;9I5Yep2U4LOySx[5Vb/?3Y~iZW<t]^QT[xo:jRWNjB[Sm<}"?X\1w~NR:+>uHNk";R<U^.M^jOF3Ho}NWN9LCMhL\x_Om(1%KJC|vTUMK/LR%JjiM-*H!\Rj7Lyl-C>LyI $fNCnj}*T5/sMwQK' #%=z{K%~D1QE1WT[U?i@CLPrc?u(.Y-d6 1>]SMOMIe+?9R\UMY5GNKMJY`=BTPKdWAX<VXHWD<O>;ZW\Ri:EVFRmEgY9O4YJDmWUV8cNKKF[WOBN@aD?MaMZ]5V[l_OQJY@5^=@PNH?HIaII:_OdL[J.]6b$Vg<?ZGO@lW4KnJLTTPHSOdGIcQVJOUIATUGd[fQUHLeJLkLV<O@TLFcODP;^>0INxqO6?M>[@G4>cc^NVTLQJRSISfLYUJQjYD7TSH?abIgc:XQSNHGH:7RKLZHf_2W26L=Ckq?Uv<[8ZF7T<-ITN:YPfM=WHSL;E0\GX_Y=58Ta\\PQFcITK5/]JFWXZLVXdDbZDO]~>ORqZ@TKGaKdD@NWT[\XSDXL@@WBIF[JLJRTFBKBJMGGjX>SE_1IjNU=>?rRO?GA:ZRgdPe`PDBOJ=UNIPP`:-VZ"""]-32
u=a[:306].reshape(-1,3);v=u@[9025,95,1];I=(stack([v//925,v%925],-1).ravel()[:204]/462-1)*repeat([3.668,10.01,5.855,5.037],[60,60,80,4])
B=((a[306:346]/47-1)*repeat([1.644,.8147],20)).reshape(-1,20)
W=((a[346:]/47-1)*repeat([1.186],400)).reshape(1,20,20)
i,j=mgrid[:100,:100];D=c_[j.ravel()-49.5,49.5-i.ravel()]
def r(p,f):
 q=p[:3];c=q[:,3];dr=c_[D/f,D[:,:1]*0-1]@q[:,:3].T;u=([-.68,-1.2,-.62]-c)/dr;v=([.68,1.2,1.06]-c)/dr;tn=maximum(minimum(u,v).max(-1),2.3);tf=maximum(minimum(maximum(u,v).min(-1),5.8),tn);s=(tf-tn)/64;t=tn[:,None]+(arange(64)+.5)*s[:,None];X=((c+dr[:,None]*t[:,:,None]-[0,0,.22])/[.68,1.2,.84]).reshape(-1,3)
 h=g=sin(c_[X,abs(X)]@I[:120].reshape(6,20)+B[0])
 for _ in' '*8:h=sin(h@W[0]+B[1]+g)
 z=h@I[120:200].reshape(20,4)+I[200:];w=-diff(exp(-cumsum(logaddexp(0,z[:,0]).reshape(-1,64)*(s*linalg.norm(dr,2,-1))[:,None],-1)),1,-1,1);return(w[:,:,None]/(1+exp(-z[:,1:].reshape(-1,64,3)))).sum(1).reshape(100,100,3)