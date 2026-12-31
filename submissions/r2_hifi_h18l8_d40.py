from numpy import*
y,x=mgrid[-50:50,-50:50]
q=r_[*rb"VF.d_}s#GF>Bqzb##hB6__]0(V]e\Tk}K43PD9b_^;%RUfSOlxD53PM;dWbR&C@b=Mle-1$S<E]QaoOQhAJb1SJXCGU-X]>>CYD_pII@IMZ<c0^QYORO\eX@aaQMQY[BGHRATZh]GM_4;eVUeV_[W?LYIP@QKRLVR>_BUqKX]JWIAPF?V_UXC:^ODA4XYgH9FWWHSXI`DUY;NE13d=XKOIcW*CbMDD;c`NKW_UAZ\QJ=EMm]OFI_aV7^UVHFP@OCY?RNPRgXQZDQW>ZMQ[`V5SWT^iT=aJ[]h2]bR;DGJYMZBQA\PZvYO?aUFVX;dE>>SUauaZ]KcNCS2:XjLB]gYZ\[/]em;7JYE>cVNQ6_=DLk17?@NYZcE^<PE.YA[HXIDpIdGkiIYNAH>4JF_CGTedHb[MZVe.=FG\O-Q]=FMYMVO/eZdM8G`NGdGEQV<7LeN^fY9PPH5]CLTWTJ`U?ha]B6_\X\IkMZN=A?jO"].reshape(27,18)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  X=c+d*t;X.T[0]=abs(X.T[0]);h=g=sin(X@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[3,-2,6]/50)