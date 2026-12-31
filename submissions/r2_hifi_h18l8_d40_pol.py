from numpy import*
y,x=mgrid[-50:50,-50:50]
q=r_[*rb"TF.e`}v#HD=@pz`##gC6^_]1(T]g[Tl~J20OD:b__=&QUeQOlxD41PM;eVaS'B?b;Nld-1#R<D]QaoNQhAJb1SJXCGU-X\>>CYD`pII@IMZ<c0^QYORO\eX@aaQMQY[BGHRATZh]GM_4;eVUeV_[X?LYHP@PKRLVS>_BUqKX^JWJAPE?V]UYC:^PDA4XYgH9FWWHSXI`DUY:LF14e>XKNHcV)CbMDE;c`MKW`UAZ]PJ>DMm]MFJ_aV7]UVHEN@PCX>RNPRgXQ\CQX>ZMQZ`V5SXS^iU=bJZ\h2]bS;DHJYMZBQA\PZvYO>aUFVW;dE==SUauaZ]KcNCS2:WjLB]gY[\[.\dm;7JYE>dUNQ6_<DLk28??NZZcE^<PD.YA[HWIDpHdGkiIYNAH?4JF_CGTedHb[MZVe/>FF\P-Q]<GMYMUO/eYdM7GaNHdHEQV=8LdN_fY9POI5]BLTWTJaV>ha]B6_^W\IkLZN<A?jO"].reshape(27,18)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X.T[0]=abs(X.T[0]);h=g=sin(X@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[3,-2,6]/50)