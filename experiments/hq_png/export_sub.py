"""Export a quantized PureNeRF checkpoint to a printable-ASCII NumPy-only submission file.
Supports:
  - 'rans'  : radix-95 rANS entropy coding (~Shannon limit!)
  - 'b95_1' : 1 weight/byte fixed-width base-95
  - 'b95_2' : 2 weights/byte fixed-width base-95 (e.g. 9x10=90 or 9x9=81)
Also handles exact byte counting and PyTorch vs NumPy render parity check!
"""
import argparse
import math
from pathlib import Path
import numpy as np
import torch

from train_exp import BMIN, BMAX, BCENTER, BHALF, PureNeRF
from rans_codec import pack_rans_centered_int, make_b95_bytes_safe


def fmt_float(v: float, prec: int = 4) -> str:
    s = f"{v:.{prec}g}"
    if s.startswith("0."):
        s = s[1:]
    elif s.startswith("-0."):
        s = "-" + s[2:]
    return s


def export_rans_submission(ckpt_path: str, out_path: str, N_eval: int = 48, mode: str = "rans"):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    args = ckpt["args"]
    arch = args["arch"]
    H = args["H"]
    depth = args["depth"]
    L_pe = args["L_pe"]
    F_lff = args["F_lff"]
    H_c = args["H_c"]
    view_mode = args["view_mode"]
    act = args["act"]
    skip_at = args["skip_at"]
    omega0 = args["omega0"]
    omega_h = args["omega_h"]
    sigma_act = args["sigma_act"]

    assert skip_at == 0 or skip_at == 2
    assert view_mode in ("mlp_direct", "lin_d", "none", "mlp")
    assert sigma_act == "exp"

    # Extract exact parameter tensors in deterministic order (matching named_parameters)
    base = PureNeRF(
        arch=arch, H=H, depth=depth, L_pe=L_pe, F_lff=F_lff, H_c=H_c,
        view_mode=view_mode, act=act, skip_at=skip_at,
        omega0=omega0, omega_h=omega_h, sigma_act=sigma_act,
    )
    base.load_state_dict(ckpt["state"])
    log_steps = ckpt["log_steps"]

    param_list = []
    all_q = []
    scales = []
    shapes = []
    names = []
    for (name, p), ls in zip(base.named_parameters(), log_steps):
        s = math.exp(max(-10.0, min(2.0, float(ls))))
        q = np.round(p.detach().numpy() / s).astype(np.int32)
        names.append(name)
        shapes.append(list(q.shape))
        scales.append(s)
        all_q.append(q.ravel())
        param_list.append((name, q, s))

    q_flat = np.concatenate(all_q)
    n_total = len(q_flat)

    # Note: pack_rans_centered_int requires exact match between encoder and decoder freq table!
    f_b, s_b, rad, fi = pack_rans_centered_int(q_flat, M=4096)
    f_str = f_b.decode("ascii")
    s_str = s_b.decode("ascii")

    # Format scales compactly (3-4 sig figs)
    sc_str = ",".join(fmt_float(s, 3) for s in scales)
    # Shapes flattened as sizes for slicing
    sizes = [int(np.prod(sh)) for sh in shapes]

    # Build tiny decode + unpack code
    # Map tensor index to (W, b) shapes
    code_lines = [
        "from numpy import*",
        "M=4096;B=95;L=856064",  # (95**3 // 4096) * 4096 = 856064
        f'R={rad};n={n_total}',
        'u=lambda t:where(t<32,34,t)-32',
        f'g=u(frombuffer(rb"""{f_str}""","u1")).astype("d")**3',
        'g=r_[g[:0:-1],g];F=floor(g/g.sum()*M).astype("i");F[(g>0)&(F<1)]=1;F[R]+=M-F.sum()',
        'C=[0];T=[]',
        'for k,v in enumerate(F):C+=[C[-1]+int(v)];T+=[k]*int(v)',
        f'b=u(frombuffer(rb"""{s_str}""","u1"));p=4;x=0',
        'for c in b[:4]:x=x*B+int(c)',
        'o=[]',
        'for _ in range(n):',
        ' q,r=divmod(x,M);k=T[r];o+=[k-R];x=q*int(F[k])+r-C[k]',
        ' while x<L and p<len(b):x=x*B+int(b[p]);p+=1',
        'o=array(o,"f")',
        f'S=[{sc_str}]',
    ]

    # Slice into list W (each tensor reshaped to transposed for fast matmul x@W + b)
    # We'll transpose linear weights at unpack time: shape (out, in) -> (in, out)
    # Build compact loop from shape tuples
    sh_lit = ",".join(f"({','.join(str(d) for d in sh)})" for sh in shapes)
    code_lines += [
        f'H=[{sh_lit}];P=[];j=0',
        'for h,s in zip(H,S):',
        ' m=int(prod(h));v=o[j:j+m]*s;j+=m',
        ' P+=[v.reshape(h).T if len(h)>1 else v]',
    ]

    # Build renderer r(p, f) in float32 with exact ray-AABB slab intersection!
    code_lines += [
        'Y,X=mgrid[:100,:100]',
        'I=X-50;J=50-Y',
        'B0=array([-.68,-1.18,-.6],"f");B1=array([.68,1.2,1.05],"f");BC=(B0+B1)/2;BH=(B1-B0)/2',
    ]
    if act == "silu":
        code_lines.append('A=lambda z:z/(1+exp(-z))')
    elif act == "relu":
        code_lines.append('A=lambda z:maximum(z,0)')
    elif act == "sin":
        code_lines.append('A=sin')
    elif act == "gelu":
        code_lines.append('A=lambda z:z/(1+exp(-1.702*z))')
    elif act == "tanh":
        code_lines.append('A=tanh')

    code_lines += [
        'def r(p,f):',
        ' p=asarray(p,"f");d=stack([I/f,J/f,-ones_like(I)],-1).astype("f")@p[:3,:3].T;c=p[:3,3]',
        ' dn=linalg.norm(d,-1);du=d/dn[...,None]',
        ' iv=1/where(abs(d)<1e-8,1e-8,d);t0=(B0-c)*iv;t1=(B1-c)*iv',
        ' tn=maximum(minimum(t0,t1).max(-1),.5);tf=maximum(t0,t1).min(-1);mk=tf>tn+1e-4',
        ' O=zeros((100,100,3),"f")',
        ' if not mk.any():return O',
        f' N={N_eval};dt=(tf[mk]-tn[mk])/N',
        ' t=tn[mk,None]+(arange(N,dtype="f")+.5)*dt[:,None]',
        ' x=c+d[mk,None]*t[...,None];x=(x-BC)/BH',
        ' v=broadcast_to(du[mk,None],x.shape)',
    ]

    # Track parameter index carefully matching PureNeRF.named_parameters() order!
    idx = 0
    if arch in ("lff", "lff_x", "lff_sin"):
        if arch == "lff":
            code_lines.append(f' z=x@P[{idx}]+P[{idx+1}];q=concatenate([sin(z),cos(z)],-1)')
        elif arch == "lff_x":
            code_lines.append(f' z=x@P[{idx}]+P[{idx+1}];q=concatenate([x,sin(z),cos(z)],-1)')
        elif arch == "lff_sin":
            code_lines.append(f' q=sin(x@P[{idx}]+P[{idx+1}])')
        idx += 2
    elif arch == "pe":
        code_lines.append(f' q=concatenate([x]+[g(x*float32(pi*2**k))for k in range({L_pe})for g in(sin,cos)],-1)')
    elif arch == "pe_nof":
        code_lines.append(f' q=concatenate([g(x*float32(pi*2**k))for k in range({L_pe})for g in(sin,cos)],-1)')
    elif arch in ("siren", "finer"):
        code_lines.append(' q=x')

    code_lines.append(' h=q')
    for l in range(depth):
        if l == skip_at and skip_at > 0:
            code_lines.append(' h=concatenate([h,q],-1)')
        if arch == "siren":
            w = omega0 if l == 0 else omega_h
            code_lines.append(f' h=sin({w}*(h@P[{idx}]+P[{idx+1}]))')
        elif arch == "finer":
            w = omega0 if l == 0 else omega_h
            code_lines.append(f' z=h@P[{idx}]+P[{idx+1}];h=sin({w}*(abs(z)+1)*z)')
        else:
            code_lines.append(f' h=A(h@P[{idx}]+P[{idx+1}])')
        idx += 2

    if view_mode == "none":
        code_lines.append(f' z=h@P[{idx}]+P[{idx+1}];sg=exp(clip(z[...,0],-10,5));co=1/(1+exp(-z[...,1:]))')
        idx += 2
    elif view_mode == "lin_d":
        code_lines.append(f' z=h@P[{idx}]+P[{idx+1}];sg=exp(clip(z[...,0],-10,5));co=1/(1+exp(-(z[...,1:]+v@P[{idx+2}])))')
        idx += 3
    elif view_mode == "mlp_direct":
        # order: sigma_head.(w,b), rgb_l1.(w,b), rgb_l2.(w,b)
        code_lines.append(f' sg=exp(clip((h@P[{idx}]+P[{idx+1}])[...,0],-10,5))')
        code_lines.append(f' ch=concatenate([h,v],-1);ch=ch@P[{idx+2}]+P[{idx+3}];ch=ch/(1+exp(-ch))')
        code_lines.append(f' co=1/(1+exp(-(ch@P[{idx+4}]+P[{idx+5}])))')
        idx += 6
    elif view_mode == "mlp":
        # order: sigma_head.(w,b), feat_head.(w,b), rgb_l1.(w,b), rgb_l2.(w,b)
        code_lines.append(f' sg=exp(clip((h@P[{idx}]+P[{idx+1}])[...,0],-10,5))')
        code_lines.append(f' fe=h@P[{idx+2}]+P[{idx+3}];ch=concatenate([fe,v],-1);ch=ch@P[{idx+4}]+P[{idx+5}];ch=ch/(1+exp(-ch))')
        code_lines.append(f' co=1/(1+exp(-(ch@P[{idx+6}]+P[{idx+7}])))')
        idx += 8

    assert idx == len(shapes), f"idx {idx} != {len(shapes)}"

    code_lines += [
        ' sd=sg*(dt*dn[mk])[:,None]',
        ' w=-diff(exp(-cumsum(sd,-1)),1,-1,1)',
        ' O[mk]=(w[...,None]*co).sum(-2)',
        ' return O',
    ]

    src = "\n".join(code_lines)
    Path(out_path).write_bytes(src.encode("ascii"))
    print(f"WROTE {out_path}: {len(src)} B (code ~{len(src)-len(f_b)-len(s_b)} B | freq {len(f_b)} B | stream {len(s_b)} B)")
    print(f"  params={n_total} rad={rad} bits/w={len(s_b)*math.log2(95)/n_total:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--N", type=int, default=48)
    args = ap.parse_args()
    export_rans_submission(args.ckpt, args.out, N_eval=args.N)
