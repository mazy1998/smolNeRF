"""Verify and benchmark code-golfed building blocks for smolNeRF."""
import ast
import time
import numpy as np

# Load train_data.npz ONLY (never tiny_nerf_data.npz!)
d = np.load("/Users/mazeyarmoeini/Desktop/dev/smolNeRF/data/train_data.npz")
imgs = d["images"].astype(np.float32)
poses = d["poses"].astype(np.float32)
focal = float(d["focal"])

# Reference OpenGL rays (exact tiny_nerf convention)
def ref_rays(p, f):
    i, j = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    dirs = np.stack([(i - 50) / f, -(j - 50) / f, -np.ones_like(i)], -1)
    rays_d = dirs @ p[:3, :3].T
    rays_o = p[:3, 3]
    return rays_o, rays_d

def test_snippet(name, code, check_fn):
    ns = {}
    exec(code, ns)
    err, ms = check_fn(ns)
    print(f"[{len(code):3d} B] {name:<42s} | max_err={err:.2e} | {ms:.3f} ms/fr")

# --- 1. Camera Ray Generators ---
print("=== 1. CAMERA RAY GENERATORS ===")
def chk_rays_fn(fn):
    errs = []
    t0 = time.perf_counter()
    for k in range(10):
        ro, rd = ref_rays(poses[k], focal)
        o2, d2 = fn(poses[k], focal)
        d2 = np.asarray(d2).reshape(100, 100, 3)
        o2 = np.asarray(o2)
        errs.append(max(np.max(np.abs(d2 - rd)), np.max(np.abs(o2 - ro))))
    return max(errs), (time.perf_counter() - t0) * 1000 / 10

ray_variants = [
    ("mgrid + array.T (unnorm, (100,100,3))",
     "from numpy import*\ndef g(p,f):y,x=mgrid[-50:50,-50:50];return p[:3,3],array([y,-x,y*0-f]).T/f@p[:3,:3].T"),
    ("mgrid + R@flat (unnorm, (10000,3))",
     "from numpy import*\ndef g(p,f):x,y=mgrid[-50:50,-50:50];return p[:3,3],(p[:3,:3]@array([y,-x,y*0-f]).reshape(3,-1)).T/f"),
    ("arange+c_ flat (unnorm, (10000,3))",
     "from numpy import*\ndef g(p,f):a=arange(-50,50);return p[:3,3],(p[:3,:3]@array([tile(a,100),-repeat(a,100),[-f]*10000])).T/f"),
    ("indices/mgrid normalized (100,100,3)",
     "from numpy import*\ndef g(p,f):y,x=mgrid[-50:50,-50:50];d=array([y,-x,y*0-f]).T;return p[:3,3],d/linalg.norm(d,2,-1,1)@p[:3,:3].T"),
    ("precomp mgrid outside r (unnorm)",
     "from numpy import*\ny,x=mgrid[-50:50,-50:50]\ndef g(p,f):return p[:3,3],array([y,-x,y*0-f]).T/f@p[:3,:3].T"),
    ("precomp d_cam (const f=100/.72) approx",
     "from numpy import*\ny,x=mgrid[-50:50,-50:50]\nD=array([y,-x,y*0-138.89]).T/138.89\ndef g(p,f):return p[:3,3],D@p[:3,:3].T"),
]
for name, code in ray_variants:
    body = code.split("def g(p,f):")[1]
    if "approx" in name:
        ns = {}
        exec(code, ns)
        err, ms = chk_rays_fn(ns["g"])
        print(f"[body={len(body):2d} B, tot={len(code):3d} B] {name:<38s} | max_err={err:.2e} | {ms:.3f} ms/fr")
    elif "normalized" in name:
        ns = {}
        exec(code, ns)
        t0 = time.perf_counter()
        errs = []
        for k in range(10):
            ro, rd = ref_rays(poses[k], focal)
            rd_n = rd / np.linalg.norm(rd, axis=-1, keepdims=True)
            o2, d2 = ns["g"](poses[k], focal)
            errs.append(np.max(np.abs(d2 - rd_n)))
        ms = (time.perf_counter() - t0) * 1000 / 10
        print(f"[body={len(body):2d} B, tot={len(code):3d} B] {name:<38s} | max_err={max(errs):.2e} | {ms:.3f} ms/fr")
    else:
        ns = {}
        exec(code, ns)
        err, ms = chk_rays_fn(ns["g"])
        print(f"[body={len(body):2d} B, tot={len(code):3d} B] {name:<38s} | max_err={err:.2e} | {ms:.3f} ms/fr")

# --- Shortest pixel grid for 2D splatting ---
print("\n=== 1b. PIXEL GRID FOR 2D SPLATTING ===")
i_ref, j_ref = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
for name, code in [
    ("mgrid[:100,:100]", "from numpy import*\nj,i=mgrid[:100,:100]"),
    ("indices((100,100))", "from numpy import*\nj,i=indices((100,100))"),
    ("arange+None", "from numpy import*\ni=arange(100);j=i[:,None]"),
    ("r_[:100] broadcast", "from numpy import*\ni=r_[:100];j=i[:,None]"),
    ("mgrid[:100,:100] centered (-50)", "from numpy import*\nj,i=mgrid[-50:50,-50:50]"),
]:
    ns = {}
    exec(code, ns)
    ok = np.all(np.broadcast_to(ns["i"], (100, 100)) == (i_ref - 50 if "-50" in code else i_ref))
    ok &= np.all(np.broadcast_to(ns["j"], (100, 100)) == (j_ref - 50 if "-50" in code else j_ref))
    body = code.split("\n")[1]
    print(f"[{len(body):2d} B] {name:<32s} | exact={ok}")

# --- 2. NeRF Volume Rendering ---
print("\n=== 2. NERF VOLUME RENDERING ===")
rng = np.random.default_rng(0)
s_test = rng.exponential(0.15, size=(100, 100, 32)).astype(np.float32)
c_test = rng.uniform(0, 1, size=(100, 100, 32, 3)).astype(np.float32)
# Exact NeRF reference (black background)
alpha_ref = 1.0 - np.exp(-s_test)
T_ref = np.cumprod(np.concatenate([np.ones((100, 100, 1)), 1.0 - alpha_ref[..., :-1]], axis=-1), axis=-1)
w_ref = T_ref * alpha_ref
rgb_ref = (w_ref[..., None] * c_test).sum(axis=-2)

for name, expr in [
    ("(-diff(exp(-cumsum(s,-1)),1,-1,1)[...,None]*c).sum(-2)",
     "(-diff(exp(-cumsum(s,-1)),1,-1,1)[...,None]*c).sum(-2)"),
    ("einsum('...i,...ic->...c',-diff(exp(-cumsum(s,-1)),1,-1,1),c)",
     "einsum('...i,...ic->...c',-diff(exp(-cumsum(s,-1)),1,-1,1),c)"),
    ("w=-diff(exp(-cumsum(s,-1)),1,-1,1);(w[...,None]*c).sum(-2)",
     "((-diff(exp(-cumsum(s,-1)),1,-1,1))[...,None]*c).sum(-2)"),
    ("exp(-cumsum(s,-1)) using cumprod(1-a) (precomputed a)",
     "(-diff(cumprod(exp(-s),-1),1,-1,1)[...,None]*c).sum(-2)"),
    ("cumsum shift: T=exp(-cumsum(s,-1));((T*expm1(s))[...,None]*c).sum(-2)",
     "((exp(-cumsum(s,-1))*-expm1(-s)/exp(-s))[...,None]*c).sum(-2)"),
    ("back-to-front loop (acc=acc*e+c*(1-e))",
     None),
    ("T-weighted with diff pad=0 on cumsum",
     "(exp(-(t:=cumsum(s,-1))+s)*-expm1(-s))[...,None]"),
]:
    from numpy import diff, exp, cumsum, cumprod, einsum, expm1
    if expr is None:
        t0 = time.perf_counter()
        acc = np.zeros((100, 100, 3), dtype=np.float32)
        for k in range(31, -1, -1):
            e = exp(-s_test[..., k:k+1])
            acc = acc * e + c_test[..., k, :] * (1 - e)
        ms = (time.perf_counter() - t0) * 1000
        err = np.max(np.abs(acc - rgb_ref))
        src = "o=0\nfor k in range(N)[::-1]:e=exp(-s[k]);o=o*e+c[k]*(1-e)"
        print(f"[{len(src):2d} B] {name:<58s} | err={err:.2e} | {ms:.2f} ms")
        continue
    if "pad=0" in name:
        expr2 = "((exp(-cumsum(s,-1)+s)*-expm1(-s))[...,None]*c).sum(-2)"
        t0 = time.perf_counter()
        out = eval(expr2, {"diff": diff, "exp": exp, "cumsum": cumsum, "cumprod": cumprod, "einsum": einsum, "expm1": expm1, "s": s_test, "c": c_test})
        ms = (time.perf_counter() - t0) * 1000
        err = np.max(np.abs(out - rgb_ref))
        print(f"[{len(expr2):2d} B] {name:<58s} | err={err:.2e} | {ms:.2f} ms")
        continue
    t0 = time.perf_counter()
    out = eval(expr, {"diff": diff, "exp": exp, "cumsum": cumsum, "cumprod": cumprod, "einsum": einsum, "expm1": expm1, "s": s_test, "c": c_test})
    ms = (time.perf_counter() - t0) * 1000
    err = np.max(np.abs(out - rgb_ref))
    print(f"[{len(expr):2d} B] {name:<58s} | err={err:.2e} | {ms:.2f} ms")

# Check NeRF ray-sphere / tight t-range
print("\n=== 2b. UNNORM vs NORM T-RANGE FOR NERF ===")
# Wait: for t = linspace(2.8, 5.4, N)
t_u = np.linspace(2.8, 5.4, 32)
# Exact raymarch sample points: x = o[None,None,None,:] + d[:,:,None,:] * t[None,None,:,None]
o, d_ray = ref_rays(poses[0], focal)
x1 = o + d_ray[:, :, None] * t_u[:, None]
x2 = o + d_ray[:, :, None] * np.arange(2.8, 5.4, 0.08)[:, None]
print("x1 shape:", x1.shape, "expr: x=o+d[:,:,None]*linspace(2.8,5.4,32)[:,None]")

# --- 3. 2D-Projected 3D Gaussian Splatter ---
print("\n=== 3. 3D GAUSSIAN SPLATTER ===")
K = 100
G_pos = rng.uniform(-0.5, 0.5, (K, 3)).astype(np.float32)
G_sig = rng.uniform(0.05, 0.25, (K,)).astype(np.float32)
G_alp = rng.uniform(0.1, 0.99, (K,)).astype(np.float32)
G_col = rng.uniform(0.0, 1.0, (K, 3)).astype(np.float32)

# Reference front-to-back isotropic splatter
def ref_splat(p, f, pos, sig, alp, col):
    pc = (pos - p[:3, 3]) @ p[:3, :3]
    z = -pc[:, 2]
    ord_ = np.argsort(z)
    pc, z, sig, alp, col = pc[ord_], z[ord_], sig[ord_], alp[ord_], col[ord_]
    px = 50 + f * pc[:, 0] / z
    py = 50 - f * pc[:, 1] / z
    # Projected 2D radius in pixels = f * sig / z
    r2 = (f * sig / z) ** 2
    i, j = np.meshgrid(np.arange(100), np.arange(100), indexing="xy")
    d2 = ((i[..., None] - px) ** 2 + (j[..., None] - py) ** 2) / (2 * r2)
    a = alp * np.exp(-d2)
    # exact alpha compositing
    T = np.cumprod(np.concatenate([np.ones((100, 100, 1)), 1 - a[..., :-1]], -1), -1)
    w = T * a
    return (w @ col)

ref_out = ref_splat(poses[0], focal, G_pos, G_sig, G_alp, G_col)

# Test golfed isotropic (vectorized @ c)
code_iso_vec = """from numpy import*
y,x=mgrid[-50:50,-50:50]
def s(p,f,P,S,A,C):
 u,v,z=((P-p[:3,3])@p[:3,:3]).T;q=f/z;o=argsort(-z);u,v,q,S,A,C=u[o],v[o],q[o],S[o],A[o],C[o]
 return-diff(cumprod(1-A*exp(-((x[...,None]+u*q)**2+(y[...,None]-v*q)**2)/(2*(S*q)**2)),-1),1,-1,1)@C"""

# Even shorter: pre-scale S -> S_eff = S * sqrt(2) so no "2*", and pre-sort indices once per call
# Wait: compare -1 vs axis=0 back-to-front loop!
code_iso_loop = """from numpy import*
i=r_[:100]-50;j=i[:,None]
def s(p,f,P,S,A,C):
 u,v,z=((P-p[:3,3])@p[:3,:3]).T;q=f/z;I=0
 for k in argsort(z):I=I+(A[k]*exp(-((i+u[k]*q[k])**2+(j-v[k]*q[k])**2)/(S[k]*q[k])**2))[...,None]*(C[k]-I)
 return I"""

# Test exact world-space inv-variance formula: (x+u*q)^2+(y-v*q)^2 / (S*q)^2 = ((x/q+u)^2 + (y/q-v)^2) / S^2 !
# WAIT A SECOND!!
# ((x + u*q)**2 + (y - v*q)**2) / (S*q)**2
# == ((x*z/f + u)**2 + (y*z/f - v)**2) / S**2   <-- wait: saves division per pixel? No, z varies per Gaussian.
# Better: pre-multiply (S_inv = 1 / (sqrt(2)*S)) -> multiply instead of divide!
code_iso_vec2 = """from numpy import*
i=r_[:100]-50;j=i[:,None]
def s(p,f,P,V,A,C):
 u,v,z=((P-p[:3,3])@p[:3,:3]).T;o=argsort(-z);u,v,z,V,A,C=u[o],v[o],z[o]/f,V[o],A[o],C[o]
 return-diff(cumprod(1-A*exp(-((i[...,None]*z+u)**2+(j[...,None]*z-v)**2)*V),-1),1,-1,1)@C"""

code_iso_loop2 = """from numpy import*
i=r_[:100]-50;j=i[:,None]
def s(p,f,P,V,A,C):
 u,v,z=((P-p[:3,3])@p[:3,:3]).T;z/=f;I=0
 for k in argsort(z):I=I+(A[k]*exp(-((i*z[k]+u[k])**2+(j*z[k]-v[k])**2)*V[k]))[...,None]*(C[k]-I)
 return I"""
# WATCH OUT: z is NEGATIVE! argsort(z) sorts from most-negative (FARTHEST) to least-negative (CLOSEST) = BACK-TO-FRONT!!
# So loop back-to-front with argsort(z) is EXACTLY RIGHT for I = I + a*(C - I)!!

# Check error & speed
V_test = 1.0 / (2.0 * G_sig ** 2)
for name, code, uses_V in [
    ("iso vectorized (S)", code_iso_vec, False),
    ("iso loop B2F (S*sqrt2)", code_iso_loop, False),
    ("iso vectorized (V=1/(2S^2))", code_iso_vec2, True),
    ("iso loop B2F (V=1/(2S^2))", code_iso_loop2, True),
]:
    ns = {}
    exec(code, ns)
    fn = ns["s"]
    arg_s = V_test if uses_V else (G_sig * np.sqrt(2) if "sqrt2" in name else G_sig)
    out = fn(poses[0], focal, G_pos, arg_s, G_alp, G_col)
    t0 = time.perf_counter()
    for k in range(10):
        _ = fn(poses[k], focal, G_pos, arg_s, G_alp, G_col)
    ms = (time.perf_counter() - t0) * 1000 / 10
    err = np.max(np.abs(out - ref_out))
    body = code.split("def s(p,f,P,")[1]
    print(f"[{len(body):3d} B] {name:<32s} | err={err:.2e} | {ms:.2f} ms/fr")

# Also test diagonal / anisotropic 3D Gaussian (full 3D covariance -> exact EWA 2D covariance!)
print("\n=== 3b. ANISOTROPIC 3D GAUSSIAN SPLATTER (EWA) ===")
# Given world-space covariance Sigma_w = L @ L.T (or R @ diag(s^2) @ R.T)
# In camera frame: pc = (x - t) @ R_cw  =>  Sigma_c = R_cw.T @ Sigma_w @ R_cw
# Using Jacobian J of (px, py) wrt (u, v, z):
#   px = 50 - f*u/z  => dpx/du = -f/z, dpx/dv = 0, dpx/dz = f*u/z^2
#   py = 50 + f*v/z  => dpy/du = 0,    dpy/dv = f/z, dpy/dz = -f*v/z^2
# Even cleaner! Keep coords in normalized image plane (u/z, v/z) = (dx, dy) where dx = (i-50)/f, dy = -(j-50)/f:
#   d(u/z) = (du - (u/z)*dz)/z
# Wait: for a 3D Gaussian with inverse-std matrix M (so mahalanobis^2 = ||(x - mu) @ M||^2):
#   ray x(t) = o + t*d  => EXACT analytic ray-Gaussian MAXIMUM (no Jacobian approximation!)
#   WHOA!! THINK ABOUT THAT FOR CODE GOLF!!
#   Let g(t) = ||(o - mu + t*d) @ M||^2 = ||a + t*b||^2 where a = (o-mu)@M, b = d@M!
#   The minimum along the ray is EXACTLY at t* = -(a.b)/(b.b), with minimum value:
#     d2_min = ||a||^2 - (a.b)^2 / ||b||^2  !!
#   WAIT: Even shorter for diagonal anisotropic (s = [sx, sy, sz]):
#     a = (o - mu) / s   (shape (K, 3))
#     b = d / s          (shape (10000, K, 3) -- or loop over K!)
#     WAIT: for loop over K:
#       a = (o - mu[k]) * iv[k]
#       b = d * iv[k]    (d is (100,100,3), iv[k] is (3,)!)
#       d2 = (a*a).sum() - (b@a)**2 / (b*b).sum(-1)
#     NO JACOBIAN, NO EIGENVALUES, NO 2x2 MATRIX INVERSE, EXACT 3D ANISOTROPY (EVEN FULL 3x3 ROTATED!),
#     AND `d2 = (a@a) - (b@a)**2 / (b@b).sum(-1)` is ~35 bytes!
#     Wait: compare byte count of exact ray-ellipsoid minimum vs EWA 2D covariance!
code_aniso_diag_loop = """from numpy import*
y,x=mgrid[-50:50,-50:50]
def s(p,f,P,V,A,C):
 d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=p[:3,3];I=0
 for k in argsort(((P-o)@p[:3,:3])[:,2]):
  a=(o-P[k])*V[k];b=d*V[k];I=I+(A[k]*exp(a@a-(b@a)**2/(b*b).sum(-1)))[...,None]*(C[k]-I)
 return I"""
# Note: sign! exp(-d2_min) = exp((b@a)^2/(b*b).sum(-1) - a@a) !!
code_aniso_diag_loop = code_aniso_diag_loop.replace("exp(a@a-(b@a)**2/(b*b).sum(-1))", "exp((b@a)**2/(b*b).sum(-1)-a@a)")

# Check against EWA exact on diagonal Gaussians!
# Full 3x3 rotated via Cholesky/factor M (K, 3, 3) is literally just `@M[k]` instead of `*V[k]`!!
code_aniso_full_loop = """from numpy import*
y,x=mgrid[-50:50,-50:50]
def s(p,f,P,M,A,C):
 d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=p[:3,3];I=0
 for k in argsort(((P-o)@p[:3,:3])[:,2]):
  a=(o-P[k])@M[k];b=d@M[k];I=I+(A[k]*exp((b@a)**2/(b*b).sum(-1)-a@a))[...,None]*(C[k]-I)
 return I"""

# Also notice: in CAMERA space, d_cam = array([y,-x,y*0-f]).T/f (constant!), and
# rotate M into camera space once per Gaussian: a = -pc[k] @ M_k, M_ck = R_cw @ M_k?
# Wait: transforming o and d into world space only needs ONE matmul for d, and avoids transforming M_k!
# WAIT: check! d@M[k] -> if we do (b*b).sum(-1), wait: (b@a) is (100,100), (b*b).sum(-1) is (100,100).
# For diagonal, we can even avoid creating b (300x faster):
#   a=(o-P[k])*V[k]; b=d*V[k] -> d2 = (a@a) - (d@(a*V[k]))**2 / (d*d@V2[k])!
# WHOA! Let's check exact accuracy & speed of that!
#   (b@a) = (d * V) @ a = d @ (a * V)
#   (b*b).sum(-1) = (d*d) @ (V*V)  (where V2 = V**2!)
# That replaces (100,100,3) multiply + sum with TWO matrix-vector dot products (100,100,3)@(3,)!!
code_aniso_diag_fast = """from numpy import*
y,x=mgrid[-50:50,-50:50]
def s(p,f,P,V,A,C):
 d=array([y,-x,y*0-f]).T/f@p[:3,:3].T;o=p[:3,3];I=0;e=d*d
 for k in argsort(((P-o)@p[:3,:3])[:,2]):
  v=V[k];a=(o-P[k])*v;I=I+(A[k]*exp((d@(a*v))**2/(e@(v*v))-a@a))[...,None]*(C[k]-I)
 return I"""

# And check exact EWA 2D covariance projection for diagonal Sigma_w = diag(s^2):
code_aniso_ewa = """from numpy import*
i=r_[:100]-50;j=i[:,None]
def s(p,f,P,S,A,C):
 R=p[:3,:3];u,v,z=((P-p[:3,3])@R).T;I=0
 for k in argsort(z):
  q=f/z[k];t=q/z[k];J=array([[-q,0,u[k]*t],[0,q,-v[k]*t]]);E=J@R.T*S[k];a,b,c=(E@E.T).ravel()[[0,1,3]];dx=i+u[k]*q;dy=j-v[k]*q;I=I+(A[k]*exp((2*b*dx*dy-c*dx*dx-a*dy*dy)/(2*(a*c-b*b))))[...,None]*(C[k]-I)
 return I"""

G_scale = rng.uniform(0.05, 0.25, (K, 3)).astype(np.float32)
G_V = 1.0 / (np.sqrt(2.0) * G_scale)
# Build full M = diag(V) to verify exact match
G_M = np.array([np.diag(v) for v in G_V], dtype=np.float32)

out_diag = None
for name, code, arg in [
    ("aniso diag exact ray-min", code_aniso_diag_loop, G_V),
    ("aniso diag fast dot", code_aniso_diag_fast, G_V),
    ("aniso full 3x3 exact ray-min", code_aniso_full_loop, G_M),
    ("aniso diag EWA 2D cov", code_aniso_ewa, G_scale),
]:
    ns = {}
    exec(code, ns)
    fn = ns["s"]
    out = fn(poses[0], focal, G_pos, arg, G_alp, G_col)
    if out_diag is None:
        out_diag = out
    t0 = time.perf_counter()
    for k in range(10):
        _ = fn(poses[k], focal, G_pos, arg, G_alp, G_col)
    ms = (time.perf_counter() - t0) * 1000 / 10
    err = np.max(np.abs(out - out_diag))
    body = code.split("def s(p,f,P,")[1]
    print(f"[{len(body):3d} B] {name:<32s} | vs_raymin={err:.2e} | {ms:.2f} ms/fr")

# Also check isotropic ray-min vs 2D splat!
G_V_iso = np.repeat(1.0 / (np.sqrt(2.0) * G_sig[:, None]), 3, axis=1)
ns = {}
exec(code_aniso_diag_fast, ns)
out_iso_raymin = ns["s"](poses[0], focal, G_pos, G_V_iso, G_alp, G_col)
print(f"Isotropic 2D splat vs exact 3D ray-min max_err = {np.max(np.abs(out_iso_raymin - ref_out)):.4e}")
print(f"  (Note: tiny diff is because exact 3D ray-min uses Euclidean ray-to-center distance, while 2D splat approximates z~const!)")

# Check code-golfed isotropic exact 3D ray-min (EVEN SHORTER than 2D splat?!)
# For isotropic, M = s*I, d is NOT normalized! Wait: if d IS normalized, (d.d) = 1!!
# d2 = ||o-P||^2 - ((o-P)@d)^2 ! Divide by 2*S^2!
# In normalized camera coords, one line:
#   d=array([y,-x,y*0-f]).T; d/=linalg.norm(d,2,-1,1); d=d@R.T
#   a=o-P[k]; I+=A[k]*exp(((d@a)**2-a@a)*V[k])
code_iso_raymin = """from numpy import*
y,x=mgrid[-50:50,-50:50]
def s(p,f,P,V,A,C):
 d=array([y,-x,y*0-f]).T;d=d/sqrt((d*d).sum(-1,keepdims=1))@p[:3,:3].T;o=p[:3,3];I=0
 for k in argsort(((P-o)@p[:3,:3])[:,2]):a=o-P[k];I=I+(A[k]*exp(((d@a)**2-a@a)*V[k]))[...,None]*(C[k]-I)
 return I"""
ns = {}
exec(code_iso_raymin, ns)
out_rm = ns["s"](poses[0], focal, G_pos, V_test, G_alp, G_col)
t0 = time.perf_counter()
for k in range(10):
    _ = ns["s"](poses[k], focal, G_pos, V_test, G_alp, G_col)
ms = (time.perf_counter() - t0) * 1000 / 10
body = code_iso_raymin.split("def s(p,f,P,")[1]
print(f"[{len(body):3d} B] iso exact 3D ray-min (norm d)  | vs_2D={np.max(np.abs(out_rm-ref_out)):.2e} | {ms:.2f} ms/fr")
