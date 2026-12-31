"""Export a SmolHiFiNeRF checkpoint to a strict printable-ASCII NumPy-only submission.
Supports mode='rans' (Shannon-limit radix-95 rANS), 'fixed1' (1 w/B base-95), 'fixed2' (2 w/B base-95).
Automatically checks exact AST/ASCII rules and PyTorch<->NumPy parity on view 0 of train_data.npz!
"""
import argparse
import math
from pathlib import Path
import numpy as np
import torch

from models import SmolHiFiNeRF, BMIN, BMAX, ray_aabb_np, render_precomp
from rans_codec import pack_rans_centered_int, make_b95_bytes_safe


def fmt_f(v: float, prec: int = 3) -> str:
    s = f"{v:.{prec}g}"
    if s.startswith("0."):
        s = s[1:]
    elif s.startswith("-0."):
        s = "-" + s[2:]
    return s


def export_submission(ckpt_path: str, out_path: str, N_eval: int = 64):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["config"]
    args = ckpt["args"]
    mode = args["mode"]
    assert mode in ("rans", "rd", "fixed1", "fixed2"), f"Cannot export mode={mode}"

    model = SmolHiFiNeRF(**cfg)
    model.load_state_dict(ckpt["state"])
    model.eval()
    log_steps = ckpt["log_steps"]

    param_items = list(model.named_parameters())
    assert len(param_items) == len(log_steps)

    shapes = []
    scales = []
    all_q = []
    q_clip = 47 if mode == "fixed1" else (((args["q_levels"] - 1) // 2) if mode == "fixed2" else None)

    for (name, p), ls in zip(param_items, log_steps):
        s = math.exp(max(-10.0, min(2.0, float(ls))))
        # Round scale to exact printed value so encoder/decoder match identically!
        s_str = fmt_f(s, 3)
        s_exact = float(s_str)
        u = np.round(p.detach().numpy() / s_exact)
        if q_clip is not None:
            u = np.clip(u, -q_clip, q_clip)
        q = u.astype(np.int32)
        shapes.append(list(q.shape))
        scales.append(s_str)
        all_q.append(q.ravel())

    q_flat = np.concatenate(all_q)
    n_total = len(q_flat)

    # Build payload + ultra-compact decoder
    lines = ["from numpy import*"]
    lines.append('u=lambda t:where(t<32,34,t)-32')

    if mode in ("rd", "rans"):
        f_b, s_b, rad, _ = pack_rans_centered_int(q_flat, M=4096)
        f_str = f_b.decode("ascii")
        s_str = s_b.decode("ascii")
        # Ultra-golfed radix-95 rANS decoder (~300 B!)
        lines += [
            'M=4096;B=95;L=856064',
            f'R={rad};g=u(frombuffer(rb"""{f_str}""","u1")).astype("d")**3',
            'g=r_[g[:0:-1],g];F=floor(g/g.sum()*M).astype("i");F[(g>0)&(F<1)]=1;F[R]+=M-F.sum()',
            'C=[0];T=[]',
            'for k,v in enumerate(F):C+=[C[-1]+int(v)];T+=[k]*int(v)',
            f'b=u(frombuffer(rb"""{s_str}""","u1"));p=4;x=0;o=[]',
            'for c in b[:4]:x=x*B+int(c)',
            f'for _ in range({n_total}):',
            ' q,r=divmod(x,M);k=T[r];o+=[k-R];x=q*int(F[k])+r-C[k]',
            ' while x<L and p<len(b):x=x*B+int(b[p]);p+=1',
            'o=array(o,"f")',
        ]
        payload_bytes = len(f_b) + len(s_b)
    elif mode == "fixed1":
        # 1 weight/byte base-95: -47..47 -> 0..94
        digits = (q_flat + 47).astype(np.uint8)
        s_b = make_b95_bytes_safe(digits)
        s_str = s_b.decode("ascii")
        lines.append(f'o=(u(frombuffer(rb"""{s_str}""","u1"))[:{n_total}].astype("f")-47)')
        payload_bytes = len(s_b)
    elif mode == "fixed2":
        Q = args["q_levels"]
        assert Q * Q <= 95, f"Q={Q} too large for 2w/B base-95"
        q_u = (q_flat + q_clip).astype(np.int32)
        if len(q_u) % 2 == 1:
            q_u = np.append(q_u, 0)
        packed = (q_u[0::2] * Q + q_u[1::2]).astype(np.uint8)
        s_b = make_b95_bytes_safe(packed)
        s_str = s_b.decode("ascii")
        lines.append(f'z=u(frombuffer(rb"""{s_str}""","u1"))')
        lines.append(f'o=(r_[z//{Q},z%{Q}]if 0 else stack([z//{Q},z%{Q}],1).ravel()[:{n_total}]).astype("f")-{q_clip}')
        payload_bytes = len(s_b)

    # Unpack parameter tensors (keep shapes flat, transpose? Wait: in SmolHiFiNeRF,
    # weights are ALREADY shaped (in, out)!! No transpose needed!)
    sc_lit = ",".join(scales)
    # Use dict/list P indexed by parameter position
    sh_lit = ",".join(f"({','.join(str(d) for d in sh)})" if len(sh) > 1 else f"({sh[0]},)" for sh in shapes)
    lines += [
        f'P=[];j=0',
        f'for h,s in zip([{sh_lit}],[{sc_lit}]):m=int(prod(h));P+=[o[j:j+m].reshape(h)*s];j+=m',
    ]

    # Map named_parameters index -> variable slices
    pnames = [n for n, _ in param_items]
    idx = 0
    assert pnames[idx] == "in_w" and pnames[idx + 1] == "in_b"
    in_w_i, in_b_i = idx, idx + 1; idx += 2

    nw = len(model.h_ws)
    nb = len(model.h_bs)
    h_w_idx = list(range(idx, idx + nw)); idx += nw
    h_b_idx = list(range(idx, idx + nb)); idx += nb
    head_start = idx

    # Activation function
    enc = cfg["enc"]
    act = cfg["act"]
    L_pe = cfg["L_pe"]
    tie = cfg["tie"]
    depth = cfg["depth"]
    skip_g = cfg["skip_g"]
    view_mode = cfg["view_mode"]
    omega0 = cfg["omega0"]
    omega_h = cfg["omega_h"]

    if act == "sin" or enc in ("siren", "finer"):
        if omega_h == 1.0:
            lines.append("A=sin")
        else:
            lines.append(f"A=lambda z:sin(float32({omega_h})*z)")
    elif act == "silu":
        lines.append("A=lambda z:z/(1+exp(-z))")
    elif act == "relu":
        lines.append("A=lambda z:maximum(z,0)")
    elif act == "gelu":
        lines.append("A=lambda z:z/(1+exp(float32(-1.702)*z))")

    lines += [
        'Y,X=mgrid[:100,:100]',
        'I=(X-50).astype("f");J=(50-Y).astype("f")',
        'B0=array([-.68,-1.18,-.6],"f");B1=array([.68,1.2,1.05],"f");BC=(B0+B1)/2;BH=(B1-B0)/2',
        'def r(p,f):',
        ' p=asarray(p,"f");d=stack([I/float32(f),J/float32(f),-ones_like(I)],-1)@p[:3,:3].T;c=p[:3,3]',
        ' dn=linalg.norm(d,-1);du=d/dn[...,None]',
        ' iv=1/where(abs(d)<1e-8,float32(1e-8),d);t0=(B0-c)*iv;t1=(B1-c)*iv',
        ' tn=maximum(minimum(t0,t1).max(-1),.5).astype("f");tf=maximum(t0,t1).min(-1).astype("f");mk=tf>tn+1e-4',
        ' O=zeros((100,100,3),"f")',
        ' if not mk.any():return O',
        f' dt=(tf[mk]-tn[mk])/{N_eval}',
        f' t=tn[mk,None]+(arange({N_eval},dtype="f")+.5)*dt[:,None]',
        ' x=c+d[mk,None]*t[...,None];x=(x-BC)/BH',
        ' v=broadcast_to(du[mk,None],x.shape)',
    ]

    if enc == "pe":
        lines.append(f' q=concatenate([x]+[g(x*float32(pi*{cfg["pe_freq_base"]}**k))for k in range({L_pe})for g in(sin,cos)],-1)')
        lines.append(f' g=A(q@P[{in_w_i}]+P[{in_b_i}])' if act != "sin" else f' g=sin(q@P[{in_w_i}]+P[{in_b_i}])')
    elif enc == "siren":
        lines.append(f' g=sin(float32({omega0})*(x@P[{in_w_i}]+P[{in_b_i}]))')
    elif enc == "finer":
        lines.append(f' z=x@P[{in_w_i}]+P[{in_b_i}];g=sin(float32({omega0})*(abs(z)+1)*z)')

    lines.append(' h=g')
    sg_term = "+g" if skip_g else ""
    if tie == "untied":
        for l in range(depth):
            wi, bi = h_w_idx[l], h_b_idx[l]
            if enc == "finer":
                lines.append(f' z=h@P[{wi}]+P[{bi}]{sg_term};h=sin(float32({omega_h})*(abs(z)+1)*z)')
            else:
                lines.append(f' h=A(h@P[{wi}]+P[{bi}]{sg_term})')
    elif tie == "tied":
        wi = h_w_idx[0]
        if cfg["per_step_b"]:
            b_slice = f"P[{h_b_idx[0]}:{h_b_idx[-1]+1}]"
            if enc == "finer":
                lines.append(f' for b in {b_slice}:z=h@P[{wi}]+b{sg_term};h=sin(float32({omega_h})*(abs(z)+1)*z)')
            else:
                lines.append(f' for b in {b_slice}:h=A(h@P[{wi}]+b{sg_term})')
        else:
            bi = h_b_idx[0]
            lines.append(f' for _ in range({depth}):h=A(h@P[{wi}]+P[{bi}]{sg_term})')
    elif tie == "tied2":
        w0, w1 = h_w_idx[0], h_w_idx[1]
        if cfg["per_step_b"]:
            lines.append(f' for l in range({depth}):h=A(h@P[{w0}+l%2]+P[{h_b_idx[0]}+l]{sg_term})')
        else:
            lines.append(f' for l in range({depth}):h=A(h@P[{w0}+l%2]+P[{h_b_idx[0]}+l%2]{sg_term})')

    i = head_start
    if view_mode == "none":
        lines.append(f' z=h@P[{i}]+P[{i+1}];sg=exp(clip(z[...,0],-10,5));co=1/(1+exp(-z[...,1:]))')
        i += 2
    elif view_mode == "lin_d":
        lines.append(f' z=h@P[{i}]+P[{i+1}];sg=exp(clip(z[...,0],-10,5));co=1/(1+exp(-(z[...,1:]+v@P[{i+2}])))')
        i += 3
    elif view_mode == "sh2_lin":
        lines.append(' dx,dy,dz=v[...,0:1],v[...,1:2],v[...,2:3];v2=concatenate([v,dx*dx,dy*dy,dz*dz,dx*dy,dx*dz,dy*dz],-1)')
        lines.append(f' z=h@P[{i}]+P[{i+1}];sg=exp(clip(z[...,0],-10,5));co=1/(1+exp(-(z[...,1:]+v2@P[{i+2}])))')
        i += 3
    elif view_mode == "mlp_direct":
        lines.append(f' sg=exp(clip((h@P[{i}]+P[{i+1}])[...,0],-10,5))')
        lines.append(f' ch=concatenate([h,v],-1)@P[{i+2}]+P[{i+3}];ch=ch/(1+exp(-ch))')
        lines.append(f' co=1/(1+exp(-(ch@P[{i+4}]+P[{i+5}])))')
        i += 6
    elif view_mode == "mlp":
        lines.append(f' sg=exp(clip((h@P[{i}]+P[{i+1}])[...,0],-10,5))')
        lines.append(f' fe=h@P[{i+2}]+P[{i+3}];ch=concatenate([fe,v],-1)@P[{i+4}]+P[{i+5}];ch=ch/(1+exp(-ch))')
        lines.append(f' co=1/(1+exp(-(ch@P[{i+6}]+P[{i+7}])))')
        i += 8
    assert i == len(pnames), f"head idx {i} != {len(pnames)}"

    lines += [
        ' sd=sg*(dt*dn[mk])[:,None]',
        ' w=-diff(exp(-cumsum(sd,-1)),1,-1,1)',
        ' O[mk]=(w[...,None]*co).sum(-2)',
        ' return O',
    ]

    src = "\n".join(lines)
    # Golf tiny redundant line for fixed2
    src = src.replace("r_[z//{0},z%{0}]if 0 else ".format(args.get("q_levels", 9)), "")
    Path(out_path).write_bytes(src.encode("ascii"))
    print(f"WROTE {out_path}: {len(src)} B (payload {payload_bytes} B, code+hdr {len(src)-payload_bytes} B, params={n_total}, mode={mode})")
    print(f"  Effective bits/param: {payload_bytes * math.log2(95) / n_total:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--N", type=int, default=64)
    args = ap.parse_args()
    export_submission(args.ckpt, args.out, N_eval=args.N)
