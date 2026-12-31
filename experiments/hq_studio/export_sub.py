#!/usr/bin/env python3
"""Quantize, entropy-code (base-93 rANS), and export StudioMLP checkpoint to printable-ASCII .py."""
import argparse
import ast
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rans_codec as rc
from train_nerf import BMAX, BMIN, StudioMLP, eval_views, load_train_npz

ROOT = Path("/Users/mazeyarmoeini/Desktop/dev/smolNeRF")


def collect_tensors(model):
    """Return ordered list of (name, numpy_float32_array, is_weight) matching forward order."""
    items = []
    def add_linear(name, lin):
        items.append((f"{name}.w", lin.weight.detach().cpu().numpy().T.astype(np.float32), True))
        items.append((f"{name}.b", lin.bias.detach().cpu().numpy().astype(np.float32), False))

    add_linear("in", model.fc_in)
    if model.tied_layers:
        add_linear("sh", model.fc_shared)
    else:
        for i, fc in enumerate(model.fcs):
            add_linear(f"h{i}", fc)
    if model.view_mode in ("none", "sh"):
        add_linear("out", model.fc_out)
    else:
        add_linear("sig", model.fc_sigma)
        add_linear("feat", model.fc_feat)
        add_linear("d1", model.fc_dir1)
        add_linear("rgb", model.fc_rgb)
    return items


def apply_quantized(model, q_tensors):
    """Load quantized numpy arrays back into model for exact PyTorch val check."""
    by_name = {n: arr for n, arr in q_tensors}
    with torch.no_grad():
        def set_lin(name, lin):
            lin.weight.copy_(torch.from_numpy(by_name[f"{name}.w"].T))
            lin.bias.copy_(torch.from_numpy(by_name[f"{name}.b"]))
        set_lin("in", model.fc_in)
        if model.tied_layers:
            set_lin("sh", model.fc_shared)
        else:
            for i, fc in enumerate(model.fcs):
                set_lin(f"h{i}", fc)
        if model.view_mode in ("none", "sh"):
            set_lin("out", model.fc_out)
        else:
            set_lin("sig", model.fc_sigma)
            set_lin("feat", model.fc_feat)
            set_lin("d1", model.fc_dir1)
            set_lin("rgb", model.fc_rgb)


def quantize_uniform(items, K=31, scale_mode="layer", w_clip_sigma=3.5, bias_step_div=2.0, delta_override=None):
    """Quantize tensors to symmetric integers in [-qmax, qmax] mapped to 0..K-1.

    Uses per-layer scale `s_l`. If delta_override is provided (list or dict), uses it.
    Returns (all_syms, scales, shapes, q_tensors, freqs).
    """
    qmax = K // 2
    assert K == 2 * qmax + 1, "K must be odd for symmetric 0-centered levels"
    syms_list = []
    scales = []
    shapes = []
    q_tensors = []

    for name, arr, is_w in items:
        if delta_override is not None and name in delta_override:
            s = float(delta_override[name])
        elif is_w:
            if scale_mode == "layer":
                std = float(np.std(arr)) + 1e-8
                mx = float(np.max(np.abs(arr))) + 1e-8
                cap = min(mx, w_clip_sigma * std)
                s = cap / qmax
            else:
                s = float(np.max(np.abs(arr))) / qmax
        else:
            mx = float(np.max(np.abs(arr))) + 1e-8
            s = mx / (qmax * bias_step_div) if bias_step_div > 1 else mx / qmax
            # Keep biases quantized with the same K symbols by clamping slightly if needed
            s = mx / qmax
        q = np.clip(np.round(arr / s), -qmax, qmax).astype(np.int64)
        syms_list.append((q + qmax).reshape(-1))
        scales.append(s)
        shapes.append(arr.shape)
        q_tensors.append((name, (q * s).astype(np.float32)))

    all_syms = np.concatenate(syms_list)
    freqs = rc.build_freq_table(all_syms, K, total=rc.M)
    return all_syms, scales, shapes, q_tensors, freqs


def encode_freqs_ascii(freqs):
    """Encode integer freqs (sum=4096) compactly into base-92 pairs (2 bytes/sym or 1 byte if <92)."""
    # Actually just list literal in Python OR 2-byte base-93 ASCII -> only 2*K bytes (~62 B for K=31)
    # Wait: even shorter: Python list literal `[...]` for K=31 is ~90 B, base-93 2-byte is 62 B!
    digits = []
    for f in freqs:
        f = int(f)
        assert 0 <= f < 93 * 93
        digits.append(f // 93)
        digits.append(f % 93)
    return rc.make_safe_bytes(digits)


def build_submission_code(model, items, all_syms, scales, freqs, K, eval_Nc=48, eval_Nf=0, codec="rans"):
    """Generate clean, fast, printable-ASCII NumPy-only submission file."""
    qmax = K // 2
    n_syms = len(all_syms)

    # Encode payload
    if codec == "rans":
        blob, _ = rc.rans_encode(all_syms, freqs)
        f_blob = encode_freqs_ascii(freqs)
        # Verify exact round-trip!
        rec = rc.rans_decode_py(blob, freqs, n_syms)
        assert np.array_equal(rec, all_syms), "rANS round-trip mismatch!"
        dec_code = (
            f"def _u(s):\n"
            f" d=frombuffer(s,'u1')-33;return(d-(d>0)).tolist()\n"
            f"F=_u(rb\"\"\"{f_blob.decode('ascii')}\"\"\");F=[F[i]*93+F[i+1]for i in range(0,{2*K},2)]\n"
            f"C=cumsum([0]+F).tolist();T=repeat(arange({K}),F).tolist()\n"
            f"D=_u(rb\"\"\"{blob.decode('ascii')}\"\"\");s=j=0\n"
            f"while s<{rc.L}:s=s*93+D[j];j+=1\n"
            f"Q=zeros({n_syms},'f')\n"
            f"for i in range({n_syms}):\n"
            f" r_=s&{rc.M-1};k=T[r_];Q[i]=k-{qmax};s=F[k]*(s>>{rc.BITS})+r_-C[k]\n"
            f" while s<{rc.L}:s=s*93+D[j];j+=1\n"
        )
    elif codec == "b93_1":
        assert K <= 93
        blob = rc.make_safe_bytes(all_syms)
        dec_code = f"d=frombuffer(rb\"\"\"{blob.decode('ascii')}\"\"\",'u1')-33;Q=(d-(d>0)).astype('f')[:{n_syms}]-{qmax}\n"
    elif codec == "pack5_3":
        assert K <= 15
        pad = (-n_syms) % 5
        sp = np.pad(all_syms, (0, pad))
        sp = sp.reshape(-1, 5).astype(np.int64)
        val = (((sp[:, 0] * 15 + sp[:, 1]) * 15 + sp[:, 2]) * 15 + sp[:, 3]) * 15 + sp[:, 4]
        d0 = val // (93 * 93)
        d1 = (val // 93) % 93
        d2 = val % 93
        digits = np.stack([d0, d1, d2], -1).reshape(-1)
        blob = rc.make_safe_bytes(digits)
        dec_code = (
            f"d=frombuffer(rb\"\"\"{blob.decode('ascii')}\"\"\",'u1')-33;d=(d-(d>0))[:{len(digits)}].reshape(-1,3).astype('i4')\n"
            f"v=d[:,0]*8649+d[:,1]*93+d[:,2];Q=empty((len(v),5),'f')\n"
            f"for k in 4,3,2,1,0:Q[:,k]=v%15-{qmax};v//=15\n"
            f"Q=Q.ravel()[:{n_syms}]\n"
        )
    else:
        raise ValueError(codec)

    # Unpack matrices with per-layer scale
    shapes_str = ",".join(f"{arr.shape}" for _, arr, _ in items)
    # Format scales compactly (5 sig figs)
    scales_str = ",".join(f"{s:.5g}" for s in scales)
    unpack = (
        f"W=[];o=0\n"
        f"for sh,sc in zip([{shapes_str}],[{scales_str}]):\n"
        f" n=int(prod(sh));W.append((Q[o:o+n]*sc).reshape(sh).astype('f'));o+=n\n"
    )

    # Build activation string
    act = model.act_name
    if act == "relu":
        act_def = "def _a(x):return maximum(x,0)\n"
    elif act == "silu":
        act_def = "def _a(x):return x/(1+exp(-clip(x,-20,20)))\n"
    elif act == "sin":
        act_def = "def _a(x):return sin(x)\n"
    elif act == "siren":
        act_def = f"def _a(x):return sin({model.siren_w0:g}*x)\n"
    elif act == "gelu":
        act_def = "def _a(x):return x/(1+exp(-clip(1.702*x,-20,20)))\n"
    else:
        raise ValueError(act)

    # Sigma activation
    sa = model.sigma_act
    if sa == "softplus":
        sig_expr = "log1p(exp(-abs(rs)))+maximum(rs,0)"
    elif sa == "relu":
        sig_expr = "maximum(rs,0)"
    elif sa == "exp":
        sig_expr = "exp(clip(rs,-10,5))"

    # PE code
    if not model.no_iso if hasattr(model, "no_iso") else model.use_iso_scale:
        pe_norm = "xn=((x-array([0,0,.245],'f'))*array([1.40845,.83333,1.15607],'f'))\n"
    else:
        pe_norm = "xn=x\n"
    if model.L_pe > 0:
        freqs_pe = ",".join(f"{(2.0**k)*model.pe_scale:.5g}" for k in range(model.L_pe))
        pe_def = (
            f"def _pe(x):\n"
            f" {pe_norm}"
            f" return concatenate([xn]+[g(xn*k)for k in({freqs_pe},)for g in(sin,cos)],-1).astype('f')\n"
        )
    else:
        pe_def = f"def _pe(x):\n {pe_norm} return xn.astype('f')\n"

    # Forward net code
    # Index into W: (w0,b0), (w1,b1), ...
    lines = ["def _net(x,dv):\n", " pe=_pe(x);h=_a(pe@W[0]+W[1])\n"]
    wi = 2
    if model.tied_layers:
        if model.skip_mode == "res":
            lines.append(f" for _ in range({model.n_layers-1}):h=h+_a(h@W[2]+W[3])\n")
        else:
            lines.append(f" for _ in range({model.n_layers-1}):h=_a(h@W[2]+W[3])\n")
        wi = 4
    else:
        for li in range(model.n_layers - 1):
            if li == model.concat_idx - 1:
                lines.append(f" h=_a(concatenate([h,pe],-1)@W[{wi}]+W[{wi+1}])\n")
            elif model.skip_mode == "res":
                lines.append(f" h=h+_a(h@W[{wi}]+W[{wi+1}])\n")
            else:
                lines.append(f" h=_a(h@W[{wi}]+W[{wi+1}])\n")
            wi += 2

    if model.view_mode == "none":
        lines.append(f" o=h@W[{wi}]+W[{wi+1}];rs=o[:,0];c=1/(1+exp(-clip(o[:,1:],-20,20)))\n")
    elif model.view_mode == "sh":
        n_sh = model.n_sh
        sh_fn = "def _sh(d):\n x,y,z=d[:,0:1],d[:,1:2],d[:,2:3]\n"
        parts = ["ones_like(x)"]
        if model.sh_deg >= 1:
            parts += ["x", "y", "z"]
        if model.sh_deg >= 2:
            parts += ["x*y", "y*z", "z*x", "x*x-y*y", "3*z*z-1"]
        sh_fn += f" return concatenate([{','.join(parts)}],-1).astype('f')\n"
        lines.append(
            f" o=h@W[{wi}]+W[{wi+1}];rs=o[:,0];co=o[:,1:].reshape(-1,3,{n_sh})\n"
            f" c=1/(1+exp(-clip((co*dv).sum(-1),-20,20)))\n"
        )
    else:
        freqs_d = ",".join(f"{(2.0**k)*math.pi:.5g}" for k in range(model.L_dir))
        lines.append(
            f" rs=(h@W[{wi}]+W[{wi+1}])[:,0];ft=h@W[{wi+2}]+W[{wi+3}]\n"
            f" de=concatenate([dv]+[g(dv*k)for k in({freqs_d},)for g in(sin,cos)],-1).astype('f')\n"
            f" hd=_a(concatenate([ft,de],-1)@W[{wi+4}]+W[{wi+5}])\n"
            f" c=1/(1+exp(-clip(hd@W[{wi+6}]+W[{wi+7}],-20,20)))\n"
        )
    lines.append(f" return ({sig_expr}),c\n")
    net_def = "".join(lines)

    # Extra helpers for SH / coarse-fine
    extra = sh_fn if model.view_mode == "sh" else ""

    if model.view_mode == "sh":
        dv_c = f"dv=repeat(_sh(u)[:,None],{eval_Nc},1).reshape(-1,1,{model.n_sh})"
        dv_f = f"dv=repeat(_sh(u)[:,None],na,1).reshape(-1,1,{model.n_sh})"
    elif model.view_mode == "mlp":
        dv_c = f"dv=repeat(u[:,None],{eval_Nc},1).reshape(-1,3)"
        dv_f = f"dv=repeat(u[:,None],na,1).reshape(-1,3)"
    else:
        dv_c = "dv=None"
        dv_f = "dv=None"

    if eval_Nf > 0:
        cdf_fn = (
            "def _sp(b,w,nf):\n"
            " w=w+1e-5;p=w/w.sum(-1,keepdims=True);c=pad(cumsum(p,-1),((0,0),(1,0)))\n"
            " u=linspace(0,1,nf,dtype='f');nr=len(w);out=empty((nr,nf),'f')\n"
            " for i in range(nr):\n"
            "  ci=c[i];bi=b[i];j=clip(searchsorted(ci,u,'right'),1,len(bi)-1)\n"
            "  dn=ci[j]-ci[j-1];t=where(dn<1e-5,0,(u-ci[j-1])/where(dn<1e-5,1,dn))\n"
            "  out[i]=bi[j-1]+t*(bi[j]-bi[j-1])\n"
            " return out\n"
        )
        render_body = (
            f" t0=tn[:,None]+((arange({eval_Nc},dtype='f')+.5)/{eval_Nc})*(tf-tn)[:,None]\n"
            f" pc=o+d[:,None]*t0[...,None];{dv_c}\n"
            f" sg,cc=_net(pc.reshape(-1,3),dv);sg=sg.reshape(nr,{eval_Nc})\n"
            f" dz=concatenate([t0[:,1:]-t0[:,:-1],(tf-t0[:,-1])[:,None]],-1)*rn\n"
            f" wc=-diff(exp(-cumsum(sg*dz,-1)),1,-1,1)\n"
            f" bm=0.5*(t0[:,1:]+t0[:,:-1]);bn=concatenate([tn[:,None],bm,tf[:,None]],-1)\n"
            f" zf=_sp(bn,wc,{eval_Nf});za=sort(concatenate([t0,zf],-1),-1);na={eval_Nc+eval_Nf}\n"
            f" pf=o+d[:,None]*za[...,None];{dv_f}\n"
            f" sf,cf=_net(pf.reshape(-1,3),dv);sf=sf.reshape(nr,na);cf=cf.reshape(nr,na,3)\n"
            f" df=concatenate([za[:,1:]-za[:,:-1],(tf-za[:,-1])[:,None]],-1)*rn\n"
            f" wf=-diff(exp(-cumsum(sf*df,-1)),1,-1,1)\n"
            f" im=zeros((100,100,3),'f');im[m]=(wf[...,None]*cf).sum(-2);return im\n"
        )
        extra += cdf_fn
    else:
        render_body = (
            f" t0=tn[:,None]+((arange({eval_Nc},dtype='f')+.5)/{eval_Nc})*(tf-tn)[:,None]\n"
            f" pc=o+d[:,None]*t0[...,None];{dv_c}\n"
            f" sg,cc=_net(pc.reshape(-1,3),dv);sg=sg.reshape(nr,{eval_Nc});cc=cc.reshape(nr,{eval_Nc},3)\n"
            f" dz=((tf-tn)/{eval_Nc})[:,None]*rn\n"
            f" wc=-diff(exp(-cumsum(sg*dz,-1)),1,-1,1)\n"
            f" im=zeros((100,100,3),'f');im[m]=(wc[...,None]*cc).sum(-2);return im\n"
        )

    b0_s = f"[{BMIN[0]:.2f},{BMIN[1]:.2f},{BMIN[2]:.2f}]"
    b1_s = f"[{BMAX[0]:.2f},{BMAX[1]:.2f},{BMAX[2]:.2f}]"
    r_def = (
        f"B0=array({b0_s},'f');B1=array({b1_s},'f');I,J=meshgrid(arange(100),arange(100))\n"
        f"def r(p,f):\n"
        f" f=float(f);D=stack([(I-50)/f,-(J-50)/f,-ones_like(I)],-1).astype('f')@p[:3,:3].T;o=p[:3,3].astype('f')\n"
        f" iv=1/where(abs(D)<1e-8,1e-8,D);ta=(B0-o)*iv;tb=(B1-o)*iv\n"
        f" tn=maximum(0,minimum(ta,tb).max(-1));tf=maximum(ta,tb).min(-1);m=tf>tn\n"
        f" d=D[m];tn=tn[m];tf=tf[m];nr=len(d);rn=linalg.norm(d,axis=-1,keepdims=True);u=d/rn\n"
        + render_body
    )

    src = "from numpy import*\n" + dec_code + unpack + act_def + pe_def + extra + net_def + r_def
    return src


def load_model_from_ckpt(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    model = StudioMLP(
        H=a["H"],
        n_layers=a["layers"],
        L_pe=a["L_pe"],
        pe_scale=a["pe_scale"],
        act=a["act"],
        skip_mode=a["skip"],
        view_mode=a["view"],
        L_dir=a["L_dir"],
        dir_H=a["dir_H"],
        sh_deg=a["sh_deg"],
        sigma_act=a["sigma_act"],
        siren_w0=a["siren_w0"],
        use_iso_scale=not a.get("no_iso", False),
        tied_layers=a.get("tied", False),
    )
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=31)
    ap.add_argument("--codec", default="rans", choices=["rans", "b93_1", "pack5_3"])
    ap.add_argument("--w_clip", type=float, default=3.5)
    ap.add_argument("--eval_Nc", type=int, default=48)
    ap.add_argument("--eval_Nf", type=int, default=0)
    ap.add_argument("--check_val", action="store_true")
    args = ap.parse_args()

    model, ck = load_model_from_ckpt(args.ckpt)
    items = collect_tensors(model)
    all_syms, scales, shapes, q_tensors, freqs = quantize_uniform(
        items, K=args.K, w_clip_sigma=args.w_clip
    )
    p = freqs[freqs > 0] / rc.M
    H = -np.sum(p * np.log2(p))
    print(f"Loaded {args.ckpt} | params={len(all_syms):,} | K={args.K} | H={H:.3f} b/sym | est={len(all_syms)*H/math.log2(93):.0f} B")

    src = build_submission_code(
        model, items, all_syms, scales, freqs, args.K,
        eval_Nc=args.eval_Nc, eval_Nf=args.eval_Nf, codec=args.codec
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(src.encode("ascii"))
    print(f"Wrote {out_path} ({len(src.encode('ascii')):,} bytes)")

    if args.check_val:
        images, poses, focal = load_train_npz()
        apply_quantized(model, q_tensors)
        vm, vmin, vmax, _ = eval_views(model, images, poses, focal, list(range(90, 100)), torch.device("cpu"),
                                       N_c=args.eval_Nc, N_f=args.eval_Nf)
        print(f"Quantized val(90..99) PSNR: {vm:.3f} dB (min {vmin:.2f}, max {vmax:.2f}) [ckpt val={ck.get('val_psnr', -1):.3f}]")


if __name__ == "__main__":
    main()
