import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_TOKEN"] = ""

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh

REPO = Path("/content/lingbot-map-v2")
VIDEO = "/content/cab_3floor_hero_tour.mp4"
FRAMES_DIR = Path("/content/cab3f40_frames")
OUT_DIR = Path("/content/outputs/cab3f40_seq")
GLB_PATH = Path("/content/outputs/lingbot_cab_3floor_40f_crisp.glb")
PREVIEW_PNG = Path("/content/outputs/lingbot_cab_3floor_40f_preview.png")

if FRAMES_DIR.exists():
    shutil.rmtree(FRAMES_DIR)
FRAMES_DIR.mkdir(parents=True, exist_ok=True)
if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)

cap = cv2.VideoCapture(VIDEO)
total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 195
pick_ids = set(np.linspace(0, total_f - 1, 40, dtype=int).tolist())
i, saved = 0, 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if i in pick_ids:
        cv2.imwrite(str(FRAMES_DIR / f"{saved:05d}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        saved += 1
    i += 1
cap.release()
print(f"[1/3] Extracted {saved} continuous frames from cab_3floor_hero_tour.mp4 ({total_f} total)", flush=True)

t0 = time.perf_counter()
proc = subprocess.run(
    [sys.executable, str(REPO / "infer.py"), "--images", str(FRAMES_DIR), "--output", str(OUT_DIR), "--no-compile"],
    cwd=str(REPO),
    capture_output=True,
    text=True,
)
elapsed = time.perf_counter() - t0
print(f"[2/3] 40-frame infer.py exit={proc.returncode} in {elapsed:.1f}s", flush=True)
if proc.returncode != 0:
    print("STDERR:", proc.stderr[-1500:], flush=True)
    raise RuntimeError(f"infer.py failed ({proc.returncode})")

npz_files = sorted(OUT_DIR.rglob("*.npz"))
img_files = sorted(FRAMES_DIR.glob("*.jpg"))
all_pts, all_cols, cam_centers = [], [], []
frame_cursor = 0

for npz_p in npz_files:
    data = np.load(npz_p, allow_pickle=True)
    depth = data["depth"]
    poses = data["poses_c2w"]
    K = data["intrinsics"]
    conf = data["depth_conf"] if "depth_conf" in data.files else None
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    for f_i in range(depth.shape[0]):
        d = depth[f_i]
        H, W = d.shape
        gy, gx = np.gradient(d)
        rel_grad = np.hypot(gx, gy) / np.maximum(d, 0.1)
        stride = 2
        ys, xs = np.mgrid[0:H:stride, 0:W:stride]
        ds = d[0:H:stride, 0:W:stride]
        gs = rel_grad[0:H:stride, 0:W:stride]
        mask = np.isfinite(ds) & (ds > 0.15) & (ds < 15.0) & (gs < 0.08)
        if conf is not None:
            cs = conf[f_i][0:H:stride, 0:W:stride]
            mask &= cs >= 1.5
        if not mask.any():
            frame_cursor += 1
            continue
        u, v, z = xs[mask].astype(np.float32), ys[mask].astype(np.float32), ds[mask].astype(np.float32)
        Ki = K[f_i] if K.ndim == 3 else K
        fx, fy, cx, cy = float(Ki[0, 0]), float(Ki[1, 1]), float(Ki[0, 2]), float(Ki[1, 2])
        pts_cam = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z, np.ones_like(z)], axis=-1)
        c2w = poses[f_i]
        cam_centers.append(c2w[:3, 3])
        all_pts.append((pts_cam @ c2w.T)[:, :3])

        bgr = cv2.imread(str(img_files[min(len(img_files) - 1, frame_cursor)]))
        rgb = cv2.cvtColor(cv2.resize(bgr, (W, H)), cv2.COLOR_BGR2RGB)
        all_cols.append(rgb[ys[mask], xs[mask]])
        frame_cursor += 1

pts = np.vstack(all_pts).astype(np.float32)
cols = np.vstack(all_cols).astype(np.uint8)
cams = np.array(cam_centers, dtype=np.float32)
print(f"[3/3] 3-Floor 40-frame CRISP points: {len(pts):,} | Cameras: {len(cams)}", flush=True)

if len(pts) > 400000:
    sel = np.random.default_rng(42).choice(len(pts), 400000, replace=False)
    pts, cols = pts[sel], cols[sel]

rgba = np.hstack([cols, np.full((len(cols), 1), 255, dtype=np.uint8)])
trimesh.PointCloud(vertices=pts, colors=rgba).export(str(GLB_PATH))
print(f"SAVED CRISP GLB: {GLB_PATH} ({GLB_PATH.stat().st_size/1e6:.2f} MB)", flush=True)

sub = np.random.default_rng(42).choice(len(pts), min(len(pts), 60000), replace=False)
p_sub, c_sub = pts[sub], cols[sub] / 255.0
fig = plt.figure(figsize=(15, 5.2), dpi=150)
ax0 = fig.add_subplot(1, 3, 1)
ax0.imshow(cv2.cvtColor(cv2.imread(str(img_files[0])), cv2.COLOR_BGR2RGB))
ax0.set_title("Input Frame 0 (cab_3floor_hero_tour)")
ax0.axis("off")

for sp, (elev, azim, title) in enumerate([(24, -55, "40-Frame 3D Perspective (conf>=1.5)"), (85, -90, "40-Frame Top-Down Floorplan")], 2):
    ax = fig.add_subplot(1, 3, sp, projection="3d")
    ax.scatter(p_sub[:, 0], p_sub[:, 2], -p_sub[:, 1], c=c_sub, s=0.8, alpha=0.9)
    ax.plot(cams[:, 0], cams[:, 2], -cams[:, 1], color="red", linewidth=2.2, marker="o", markersize=3, label="40-frame path")
    ax.legend(loc="upper right", fontsize=8)
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title)
    ax.set_xlabel("X"); ax.set_ylabel("Z"); ax.set_zlabel("-Y")

fig.suptitle(f"LingBot-Map 2.0 on T4 (Patched FP16-SDPA) — cab_3floor 40 Frames ({len(pts):,} pts, {elapsed:.1f}s)", fontweight="bold")
fig.tight_layout()
fig.savefig(str(PREVIEW_PNG))
print(f"SAVED PREVIEW: {PREVIEW_PNG}", flush=True)
