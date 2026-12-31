import math
import numpy as np
import torch
import torch.nn.functional as F

DATA_PATH = "/Users/mazeyarmoeini/Desktop/dev/smolNeRF/data/train_data.npz"

# Verified tight visual hull bbox (with slight margin)
# Exact VH at 0.05 grid: x in [-0.625, 0.625], y in [-1.1, 1.1], z in [-0.5, 1.0]
BBOX_MIN = (-0.65, -1.15, -0.55)
BBOX_MAX = (0.65, 1.15, 1.05)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_train_val(n_train=90, device=None):
    d = np.load(DATA_PATH)
    imgs = d["images"].astype(np.float32)
    poses = d["poses"].astype(np.float32)
    focal = float(d["focal"])
    if device is None:
        device = get_device()
    data = {
        "imgs_np": imgs,
        "poses_np": poses,
        "focal": focal,
        "train_imgs": torch.from_numpy(imgs[:n_train]).to(device),
        "train_poses": torch.from_numpy(poses[:n_train]).to(device),
        "val_imgs": torch.from_numpy(imgs[n_train:]).to(device),
        "val_poses": torch.from_numpy(poses[n_train:]).to(device),
        "device": device,
    }
    return data


def precompute_rays_np(poses, focal):
    """Exact OpenGL ray convention matching eval.py / bmild tiny_nerf."""
    H, W = 100, 100
    i, j = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")
    dirs = np.stack([(i - 50) / focal, -(j - 50) / focal, -np.ones_like(i)], -1).astype(np.float32)
    # dirs: (100, 100, 3)
    rays_d = np.einsum("hwc,njc->nhwj", dirs, poses[:, :3, :3]).astype(np.float32)
    rays_o = np.broadcast_to(poses[:, None, None, :3, 3], rays_d.shape).copy().astype(np.float32)
    return rays_o, rays_d


def ray_aabb_intersect(ro, rd, bmin, bmax):
    """Slab intersection. ro, rd: (..., 3). Returns t0, t1, hit."""
    inv_d = torch.where(rd.abs() > 1e-8, 1.0 / rd, torch.full_like(rd, 1e8))
    t_a = (bmin - ro) * inv_d
    t_b = (bmax - ro) * inv_d
    t_lo = torch.minimum(t_a, t_b).amax(-1)
    t_hi = torch.maximum(t_a, t_b).amin(-1)
    t0 = torch.clamp(t_lo, min=0.0)
    t1 = torch.maximum(t_hi, t0)
    hit = t_hi > t0
    return t0, t1, hit


def sample_points_aabb(ro, rd, n_samples, bmin, bmax, rand=False):
    """Sample n_samples points strictly inside ray-AABB intersection."""
    t0, t1, hit = ray_aabb_intersect(ro, rd, bmin, bmax)
    # (N,) -> (N, S)
    u = torch.linspace(0.5 / n_samples, 1.0 - 0.5 / n_samples, n_samples, device=ro.device)
    if rand:
        jitter = (torch.rand(ro.shape[0], n_samples, device=ro.device) - 0.5) / n_samples
        u = torch.clamp(u[None, :] + jitter, 0.0, 1.0)
    else:
        u = u[None, :]
    ts = t0[:, None] + (t1 - t0)[:, None] * u  # (N, S)
    dt = (t1 - t0) / n_samples  # (N,)
    # Note: in unnormalized tiny_nerf dirs, distance = dt * ||rd||
    d_norm = torch.linalg.norm(rd, dim=-1)
    dts = dt * d_norm  # (N,)
    pts = ro[:, None, :] + rd[:, None, :] * ts[:, :, None]  # (N, S, 3)
    return pts, dts, hit


def volume_render(sigma, rgb, dts, hit=None):
    """Exact black-background NeRF volume rendering.
    sigma: (N, S) >= 0
    rgb: (N, S, 3) in [0, 1]
    dts: (N,) or (N, S)
    """
    if dts.ndim == 1:
        s = sigma * dts[:, None]
    else:
        s = sigma * dts
    if hit is not None:
        s = s * hit[:, None].float()
    # exact transmittance: T_i = exp(-sum_{j<i} s_j)
    cs = torch.cumsum(s, dim=-1)
    exp_neg_cs = torch.exp(-cs)
    prev = torch.cat([torch.ones_like(exp_neg_cs[:, :1]), exp_neg_cs[:, :-1]], dim=-1)
    w = prev - exp_neg_cs  # T_i * (1 - exp(-s_i))
    out = (w[:, :, None] * rgb).sum(dim=1)
    return out


def compute_psnr_batch(pred, gt):
    """Mean per-view PSNR. pred, gt: (V, 100, 100, 3)."""
    psnrs = []
    for v in range(pred.shape[0]):
        mse = float(np.mean((np.clip(pred[v], 0.0, 1.0) - gt[v]) ** 2))
        psnrs.append(99.99 if mse <= 0 else -10.0 * math.log10(mse))
    return float(np.mean(psnrs)), float(np.min(psnrs)), float(np.max(psnrs)), psnrs


def ascii91_encode(ints):
    """Encode ints in 0..90 into printable ASCII bytes safe for Python rb\"...\".
    Uses chr(35..126) excluding backslash (chr(92))."""
    chars = []
    for v in ints:
        assert 0 <= v <= 90, f"value {v} out of range 0..90"
        c = v + 35
        if c >= 92:
            c += 1
        chars.append(c)
    return bytes(chars).decode("ascii")


def ascii92_encode(ints):
    """Encode ints in 0..91 into printable ASCII bytes 35..126 safe for Python rb\"...\".
    Wait: if backslash is inside rb\"...\", it's safe EXCEPT before \" or at end!"""
    chars = [int(v) + 35 for v in ints]
    assert all(35 <= c <= 126 for c in chars)
    s = bytes(chars).decode("ascii")
    # Check trailing backslash
    if s.endswith("\\"):
        raise ValueError("Ends with backslash — adjust last value or append dummy")
    return s


def encode_radix(vals, radices):
    """Pack array of non-negative ints (each in 0..radices[i]-1) into base-91 digits."""
    # Exact big-int packing (Python arbitrary precision!)
    acc = 0
    for v, r in zip(reversed(vals), reversed(radices)):
        acc = acc * int(r) + int(v)
    # Count exact digits needed for total product
    tot = 1
    for r in radices:
        tot *= int(r)
    digits = []
    while tot > 1:
        digits.append(acc % 91)
        acc //= 91
        tot = (tot + 90) // 91
    return digits
