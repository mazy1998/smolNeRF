from numpy import*
y,x=mgrid[-50:50,-50:50]+.5
q=r_[*rb"J^HkL#~~2##7W\xxfn=F#pafWdbQCL:QHO@MMO`BZi[J_eVi_U?S9PKJHHMT[CXlcL[XN~XPE`<UO7ZDN[PLPkrT\h^q2P^p|U.CED[iW>RQ?LHe4:IbUU]XPPLRNQN^@M`gSVGO`5BLHX=>G/FaTTQDH8<A\TQ\auSSNHT=+=]a>H^HWUW@Rt2DOu\ZIKNCED`ceDPOc`jVDO^]DIb`VG>\KIY]UT7Pp:D2V?`KFS:E9SAAMMDD]KILX^URiD?GZLXSGBZgdE`<>IU\?;I?R\=M{NTNEOVDV<KFbZ\HK?CFYtGE=TO]KKMWL;MhMX_XNQITOP4/b6L]Mi?BI^\MKQQR`HcN<PSXCI^BNNULLK[7DPG_K=;MXb[H]]qJON5OIAgET^ID7KUrM[F`>eJ@H9VBPJMIUIA<YZWH>U]MQN9OBWTSAGd``DNKE:gTIKBWk_F\]NQ^]a6MS_ScIW=Z?SIF8Xhcj@ZB8^KE-7fQa^WFP]edqNYUaI4K>]X>MSZQKhTGl_JMF]hSOQTJYbTI\Uc2KFFS?OZQUKK2HF6?<T<]SQONacXUFPQPFD5N^MQIgI6>[b[O\,;[DBYY?YV`h][VZQX?QB>Lm[At^OSLZ\QZKUPLamM]\TUP_FK=^WLHde*P9fEA?TTTERVfYOHj0E_KZRFZWO5QLb6bNK\FWX"].reshape(31,22)/40-2
def r(p,f):
 *R,c=p[:3].T;d=array([y,-x,y*0-f]).T/f@R;o=0
 for t in r_[5.3:2.8:32j]:
  h=g=sin((c+d*t)@q[5:8]*3+q[4])
  for _ in' '*8:h=sin(h@q[9:]+q[8]+g)
  a,*b=(h@q[:4].T).T;e=exp(-a.clip(0)/4);o=o*e+(1-e)/(1+exp(b))
 return o.T*(1+c@[.033,-.035,.099])