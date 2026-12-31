from numpy import*
y,x=mgrid[-50:50,-50:50]+.5
q=r_[*rb"7f/PF|#|E]7pm(~a&#9)~9QF\LPRF`jlb<=UtWELZK?QBQLNOE\bka;?RlY;SZL;Q6?SI?CIViYDHR]_*^W[UCORF,gkAQST:M@ER0]S<^IKMBf<iOVQcYT\UWPVTFMADIOYZ?P[oX@7EYKP=nMRG>YU\HE9FXJypLO\_(`aC[6EMS-]SFE[ZWt_AGO=wQP>RJXHDXQ74\QWPYHcP6LQR\_CSYOQ\sgIRGDUFPIF=bW@Y[bOb[X54IH5U\KpOZV<WVFAF9CGQ8PKTFSP\>TGQEZUdZRCH5[JRM^6EVIfMU<[HZSq-WG\RYIPCTPE_D8TNLAI`2cDP[=D^Y]KMZR9L5K[3WbJMHCFSAgZD@^VPO[^>s]M^W<KKeRYW[jFKQRFTI`cX_N@ZLQV>[ZNDSLPYE?PC_F=WXeNI7@L84\RYYOVJb<LUNGQW\BYRFEXG;GD^VRC:AG[S3EdoaHRLK+bLYRDH?U>ac?^Y;iYJN?aIKO^DaWcUQ@oBvJZg@XO3MDPJNPcETGb[DXLH@rJhQ]RISCOKI]TA]QXl?hAM>R.T86V^YIpdIAUBU?SR@g9SJ@NAacOc3eWJ[DSBlXHX`_IIe/8A_CJ]ELCNENC3RX<PFglAKDJQ7DZI@"].reshape(30,21)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o,u=0,2.0001
 for t in r_[5.3:2.8:32j]:
  h=g=sin((c+d*t)@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;v=tanh(a+1)+1.0001;e=minimum(1,u/v);u=v;o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[.02,-.022,.028])