import numpy as np

d = np.load('/Users/mazeyarmoeini/Desktop/dev/smolNeRF/data/train_data.npz')
imgs = d['images'].astype(np.float32)
poses = d['poses'].astype(np.float32)
focal = float(d['focal'])

# Compute visual hull on a fine grid
xs = np.linspace(-1.0, 1.0, 81)
ys = np.linspace(-1.3, 1.3, 105)
zs = np.linspace(-1.0, 1.3, 93)
X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

alive = np.ones(len(pts), dtype=bool)
fg = (imgs.max(-1) > 0.005)
# Dilate fg by 1 pixel to be conservative
from scipy.ndimage import binary_dilation
fg_dil = np.array([binary_dilation(m, iterations=1) for m in fg])

for v in range(100):
    p = poses[v]
    pc = (pts[alive] - p[:3, 3]) @ p[:3, :3]
    z = -pc[:, 2]
    px = np.round(50.0 + focal * pc[:, 0] / z).astype(int)
    py = np.round(50.0 - focal * pc[:, 1] / z).astype(int)
    inb = (z > 0.1) & (px >= 0) & (px < 100) & (py >= 0) & (py < 100)
    ok = np.zeros(alive.sum(), dtype=bool)
    idx = np.where(inb)[0]
    ok[idx] = fg_dil[v, py[idx], px[idx]]
    alive_idx = np.where(alive)[0]
    alive[alive_idx[~ok]] = False

vh = pts[alive]
print("Visual hull points:", len(vh))
print("bbox min:", vh.min(0))
print("bbox max:", vh.max(0))

# Also compute ray t bounds (unnormalized ray_d) intersecting this hull
i, j = np.meshgrid(np.arange(100), np.arange(100), indexing='xy')
dirs_cam = np.stack([(i - 50) / focal, -(j - 50) / focal, -np.ones_like(i)], -1)
t_mins, t_maxs = [], []
for v in range(100):
    p = poses[v]
    # Project vh into cam frame: z_cam = -(x-o)@R[:,2] is EXACTLY unnormalized t!
    pc = (vh - p[:3, 3]) @ p[:3, :3]
    t = -pc[:, 2]
    t_mins.append(t.min())
    t_maxs.append(t.max())
print("Exact unnorm t range over all 100 views:", min(t_mins), max(t_maxs))
print("Exact per-view t span max:", max(mx - mn for mn, mx in zip(t_mins, t_maxs)))

# What fraction of rays hit the tight bbox?
bmin = vh.min(0) - 0.05
bmax = vh.max(0) + 0.05
print("Padded bbox:", bmin, bmax)

# Check normalized ray t vs unnormalized ray t
ts = np.linspace(2.75, 5.35, 64)
hits = 0
tot = 0
ray_hits = 0
for v in range(100):
    p = poses[v]
    d = dirs_cam @ p[:3, :3].T
    o = p[:3, 3]
    X_r = o[None, None, None, :] + d[:, :, None, :] * ts[None, None, :, None]
    m = np.all((X_r >= bmin) & (X_r <= bmax), axis=-1)
    hits += m.sum()
    tot += m.size
    ray_hits += m.any(-1).sum()
print(f"Sample hit rate in padded bbox: {hits/tot*100:.2f}% | ray hit rate: {ray_hits/(100*100*100)*100:.2f}%")

# Check mirror asymmetry on visual hull and images
# Simple check: X-flipped voxel IoU
vh_set = set(map(tuple, np.round(vh * 100).astype(int)))
vh_flip = set((-x, y, z) for x, y, z in vh_set)
print("X-mirror visual hull IoU:", len(vh_set & vh_flip) / len(vh_set | vh_flip))
print("Tighter x range:", vh[:,0].min(), vh[:,0].max())
