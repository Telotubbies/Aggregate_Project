#!/usr/bin/env bash
# =============================================================================
# LingBot-Map 2.0 (Robbyant/lingbot-map-v2) — Google Colab L4 GPU CLI Runner
#
# Usage inside Colab Terminal (Runtime: NVIDIA L4 24 GB):
#   bash run_lingbot_map2_colab.sh /content/your_video.mp4
# =============================================================================
set -euo pipefail

VIDEO_PATH="${1:-/content/input.mp4}"
FPS="${2:-2}"
MAX_FRAMES="${3:-80}"
WORKDIR="/content/lingbot-map-v2"
FRAMES_DIR="/content/frames"
OUT_DIR="/content/outputs/seq"

echo "=== [1/5] Checking NVIDIA L4 GPU ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv

echo "=== [2/5] Cloning Robbyant/lingbot-map-v2 ==="
if [ ! -d "$WORKDIR" ]; then
  git clone https://github.com/Robbyant/lingbot-map-v2.git "$WORKDIR"
fi
cd "$WORKDIR"

echo "=== [3/5] Installing PyTorch >= 2.8 (CUDA 12.8), FlashInfer & package ==="
if ! python3 - <<'PY'
import torch
major, minor = map(int, torch.__version__.split("+")[0].split(".")[:2])
print(f"Current torch: {torch.__version__} (CUDA={torch.version.cuda})")
assert (major, minor) >= (2, 8), "UPGRADE_TORCH"
PY
then
  pip install -q torch==2.8.0 torchvision --index-url https://download.pytorch.org/whl/cu128
fi

pip install -q --index-url https://pypi.org/simple flashinfer-python || echo "[Warn] FlashInfer skipped; will fall back to PyTorch SDPA"
pip install -q -e .
pip install -q opencv-python-headless trimesh huggingface_hub

echo "=== [4/5] Extracting RGB frames from $VIDEO_PATH (${FPS} fps, max ${MAX_FRAMES}) ==="
if [ ! -f "$VIDEO_PATH" ]; then
  echo "ERROR: Video not found at $VIDEO_PATH"
  echo "Upload a video (ideally moving camera / walk-around scan) to $VIDEO_PATH first."
  exit 1
fi
rm -rf "$FRAMES_DIR"
mkdir -p "$FRAMES_DIR"
python3 - "$VIDEO_PATH" "$FRAMES_DIR" "$FPS" "$MAX_FRAMES" <<'PY'
import sys, cv2
from pathlib import Path

vid, out_dir, target_fps, max_f = sys.argv[1], Path(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
cap = cv2.VideoCapture(vid)
src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
step = max(1, int(round(src_fps / target_fps)))
i, saved = 0, 0
while saved < max_f:
    ok, frame = cap.read()
    if not ok:
        break
    if i % step == 0:
        cv2.imwrite(str(out_dir / f"{saved:05d}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        saved += 1
    i += 1
cap.release()
print(f"Extracted {saved} frames to {out_dir} (source {src_fps:.1f} fps, stride {step})")
PY

echo "=== [5/5] Running LingBot-Map 2.0 Streaming 3D Reconstruction ==="
mkdir -p "$OUT_DIR"
python3 infer.py --images "$FRAMES_DIR" --output "$OUT_DIR"

echo "=== Exporting Colored Point Cloud GLB for Vissointan Digital Twin ==="
python3 - "$OUT_DIR" "$FRAMES_DIR" "/content/outputs/reconstructed_scene.glb" <<'PY'
import sys, glob
from pathlib import Path
import cv2, numpy as np, trimesh

out_dir, frames_dir, glb_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
npz_files = sorted(out_dir.glob("*.npz"))
if not npz_files:
    print("No .npz files found directly in", out_dir, "— checking subdirectories...")
    npz_files = sorted(out_dir.rglob("*.npz"))
print(f"Found {len(npz_files)} npz prediction file(s)")

all_pts, all_cols = [], []
img_files = sorted(frames_dir.glob("*.jpg"))

for idx, npz_p in enumerate(npz_files):
    data = np.load(npz_p, allow_pickle=True)
    keys = list(data.keys())
    if idx == 0:
        print("NPZ keys:", keys)
    depth = data.get("depth") if "depth" in data else data.get("depths")
    poses = data.get("poses_c2w") if "poses_c2w" in data else data.get("poses")
    K = data.get("intrinsics") if "intrinsics" in data else data.get("K")
    conf = data.get("conf") if "conf" in data else data.get("confidence")
    if depth is None or poses is None or K is None:
        continue

    if depth.ndim == 2:
        depth = depth[None, ...]
        poses = poses[None, ...]
        K = K[None, ...]
        if conf is not None and conf.ndim == 2:
            conf = conf[None, ...]

    for f_i in range(depth.shape[0]):
        d = depth[f_i]
        H, W = d.shape
        # Subsample grid by 4x for fast clean GLB
        stride = 4
        ys, xs = np.mgrid[0:H:stride, 0:W:stride]
        ds = d[0:H:stride, 0:W:stride]
        mask = np.isfinite(ds) & (ds > 0.05) & (ds < 60.0)
        if conf is not None:
            cs = conf[f_i][0:H:stride, 0:W:stride]
            mask &= cs >= np.percentile(cs[mask], 35) if mask.any() else mask

        if not mask.any():
            continue
        u, v, z = xs[mask].astype(np.float32), ys[mask].astype(np.float32), ds[mask].astype(np.float32)
        Ki = K[f_i] if K.ndim == 3 else K
        fx, fy, cx, cy = float(Ki[0, 0]), float(Ki[1, 1]), float(Ki[0, 2]), float(Ki[1, 2])
        xc = (u - cx) * z / fx
        yc = (v - cy) * z / fy
        pts_cam = np.stack([xc, yc, z, np.ones_like(z)], axis=-1)
        c2w = poses[f_i]
        if c2w.shape == (3, 4):
            c2w = np.vstack([c2w, [0, 0, 0, 1]])
        pts_w = (pts_cam @ c2w.T)[:, :3]
        all_pts.append(pts_w)

        img_idx = min(len(img_files) - 1, idx if len(npz_files) > 1 else f_i)
        bgr = cv2.imread(str(img_files[img_idx]))
        rgb = cv2.cvtColor(cv2.resize(bgr, (W, H)), cv2.COLOR_BGR2RGB)
        cols = rgb[ys[mask], xs[mask]]
        all_cols.append(cols)

if all_pts:
    pts = np.vstack(all_pts)
    cols = np.vstack(all_cols)
    # Cap at 250k points for fast web GLB loading
    if len(pts) > 250000:
        sel = np.random.default_rng(42).choice(len(pts), 250000, replace=False)
        pts, cols = pts[sel], cols[sel]
    rgba = np.hstack([cols, np.full((len(cols), 1), 255, dtype=np.uint8)])
    pc = trimesh.PointCloud(vertices=pts, colors=rgba)
    pc.export(str(glb_path))
    print(f"Exported GLB: {glb_path} ({len(pts):,} points, {glb_path.stat().st_size/1e6:.2f} MB)")
else:
    print("Could not auto-export GLB (inspect NPZ keys above or run: python demo.py --predictions /content/outputs/seq --mask-sky)")
PY

echo ""
echo "DONE! To launch interactive Viser 3D Viewer with Export GLB button on Colab:"
echo "  python3 demo.py --predictions $OUT_DIR --mask-sky &"
echo "  npx --yes cloudflared tunnel --url http://localhost:8080"
