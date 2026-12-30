"""Patch LingBot-Map 2.0 PagedKVCache to use native FP16 PyTorch SDPA on Turing (sm_75 / Tesla T4)
instead of FlashInfer FA2 (which requires sm_80+ and crashes with cudaErrorLaunchFailure on frame 9),
then run 40 continuous overlapping frames of `apartment` with official `conf_threshold=1.5` filtering!
"""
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
import torch
import trimesh
from huggingface_hub import hf_hub_download

REPO = Path("/content/lingbot-map-v2")
CACHE_PY = REPO / "lingbot_map2" / "layers" / "flashinfer_cache.py"

# 1. Patch flashinfer_cache.py cleanly for sm_75 (T4) using mathematically identical SDPA
src = CACHE_PY.read_text(encoding="utf-8")
if "USE_SDPA_FALLBACK" not in src:
    patched = """# Copyright 2026 The Robbyant Team Authors. All rights reserved.
# Patched with pure-PyTorch FP16 SDPA fallback for Turing GPUs (sm_75 / Tesla T4).
import collections
import math
import torch
import torch.nn.functional as F

USE_SDPA_FALLBACK = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8


class PagedKVCache:
    def __init__(
        self,
        *,
        layers,
        heads,
        dim,
        patches,
        special=5,
        scale=8,
        window=64,
        capacity=1024,
        device="cuda",
        dtype=torch.bfloat16,
        offload_kv=False,
    ):
        if min(layers, heads, dim, patches, special, scale, window) <= 0:
            raise ValueError("paged cache dimensions, prefix and window must be positive")
        if capacity < scale:
            raise ValueError("capacity must accommodate the initialization prefix")
        self.layers, self.heads, self.dim = layers, heads, dim
        self.patches, self.special, self.scale, self.window = patches, special, scale, window
        self.capacity = capacity
        self.device = torch.device(device)
        self.dtype = dtype
        self.offload_kv = bool(offload_kv)
        self.patch_pages = min(scale + window, capacity) + 1
        self.special_pages = math.ceil((capacity + 1) * special / patches)
        layer_shape = (self.patch_pages + self.special_pages, 2, patches, heads, dim)
        if self.offload_kv:
            try:
                self.cpu_pool = [torch.empty(layer_shape, device="cpu", dtype=dtype, pin_memory=True) for _ in range(layers)]
            except RuntimeError:
                self.cpu_pool = [torch.empty(layer_shape, device="cpu", dtype=dtype) for _ in range(layers)]
            self.gpu_buf = torch.empty(layer_shape, device=device, dtype=dtype)
            self.pool = None
        else:
            self.cpu_pool = None
            self.gpu_buf = None
            self.pool = [torch.empty(layer_shape, device=device, dtype=dtype) for _ in range(layers)]
        self.active = collections.deque()
        self.free = list(range(self.patch_pages - 1, -1, -1))
        self.count = 0
        self.pending = None
        self.use_sdpa = USE_SDPA_FALLBACK
        if not self.use_sdpa:
            import flashinfer
            self.workspace = torch.empty(64 << 20, dtype=torch.uint8, device=device)
            self.wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self.workspace, kv_layout="NHD", backend="fa2"
            )

    def begin(self):
        if self.pending is not None:
            raise RuntimeError("nested append")
        if self.count >= self.capacity:
            raise ValueError("keyframe capacity reached")
        page = self.free[-1]
        active = list(self.active) + [(self.count, page)]
        active = [
            (i, p) for i, p in active
            if i < self.scale or i >= max(self.scale, self.count + 1 - self.window)
        ]
        tokens = (self.count + 1) * self.special
        pages = [p for _, p in active] + list(
            range(self.patch_pages, self.patch_pages + math.ceil(tokens / self.patches))
        )
        self.pending = {"page": page, "active": active, "written": set()}
        if not self.use_sdpa:
            self.wrapper.plan(
                torch.tensor([0, self.patches + self.special], dtype=torch.int32, device=self.device),
                torch.tensor([0, len(pages)], dtype=torch.int32, device=self.device),
                torch.tensor(pages, dtype=torch.int32, device=self.device),
                torch.tensor([tokens % self.patches or self.patches], dtype=torch.int32, device=self.device),
                self.heads, self.heads, self.dim, self.patches,
                causal=False, pos_encoding_mode="NONE",
                q_data_type=self.dtype, kv_data_type=self.dtype,
            )

    def write(self, layer, k, v):
        if self.pending is None or layer in self.pending["written"]:
            raise RuntimeError("invalid write")
        if k.dtype != self.dtype or v.dtype != self.dtype:
            raise TypeError("no silent KV conversion")
        target_pool = self.cpu_pool[layer] if self.offload_kv else self.pool[layer]
        page = self.pending["page"]
        for bank, x in enumerate((k, v)):
            target_pool[page, bank].copy_(x[self.special :])
            start = self.count * self.special
            done = 0
            while done < self.special:
                p, off = divmod(start + done, self.patches)
                take = min(self.special - done, self.patches - off)
                target_pool[self.patch_pages + p, bank, off : off + take].copy_(x[done : done + take])
                done += take
        self.pending["written"].add(layer)

    def run(self, layer, q):
        if layer not in self.pending["written"]:
            raise RuntimeError("query before write")
        if q.dtype != self.dtype:
            raise TypeError("query dtype mismatch")
        if self.use_sdpa:
            pool = self.cpu_pool[layer] if self.offload_kv else self.pool[layer]
            p_ids = [p for _, p in self.pending["active"]]
            total_spec = (self.count + 1) * self.special
            n_spec_pages = math.ceil(total_spec / self.patches)
            kv_p = pool[p_ids].to(self.device, non_blocking=True)
            kv_s = pool[self.patch_pages : self.patch_pages + n_spec_pages].to(self.device, non_blocking=True)
            k_all = torch.cat([kv_p[:, 0].reshape(-1, self.heads, self.dim),
                               kv_s[:, 0].reshape(-1, self.heads, self.dim)[:total_spec]], dim=0)
            v_all = torch.cat([kv_p[:, 1].reshape(-1, self.heads, self.dim),
                               kv_s[:, 1].reshape(-1, self.heads, self.dim)[:total_spec]], dim=0)
            # Run SDPA in native Turing FP16 tensor cores, cast back to self.dtype
            q_h = q.transpose(0, 1).unsqueeze(0).to(torch.float16)
            k_h = k_all.transpose(0, 1).unsqueeze(0).to(torch.float16)
            v_h = v_all.transpose(0, 1).unsqueeze(0).to(torch.float16)
            out = F.scaled_dot_product_attention(q_h, k_h, v_h)
            return out[0].transpose(0, 1).to(self.dtype).contiguous()
        if self.offload_kv:
            pool_l = self.cpu_pool[layer]
            used_patch_max = max(p for _, p in self.pending["active"]) + 1
            used_spec = math.ceil((self.count + 1) * self.special / self.patches)
            self.gpu_buf[:used_patch_max].copy_(pool_l[:used_patch_max], non_blocking=True)
            self.gpu_buf[self.patch_pages : self.patch_pages + used_spec].copy_(
                pool_l[self.patch_pages : self.patch_pages + used_spec], non_blocking=True
            )
            return self.wrapper.run(q.contiguous(), self.gpu_buf)
        return self.wrapper.run(q.contiguous(), self.pool[layer])

    def commit(self):
        if self.pending is None or len(self.pending["written"]) != self.layers:
            raise RuntimeError("incomplete append")
        page = self.free.pop()
        assert page == self.pending["page"]
        self.active.append((self.count, page))
        self.count += 1
        while len(self.active) > self.scale + self.window:
            index, page = self.active[self.scale]
            del self.active[self.scale]
            self.free.append(page)
        self.pending = None

    def rollback(self):
        self.pending = None
"""
    CACHE_PY.write_text(patched, encoding="utf-8")
    print("[PATCH] Installed T4 sm_75 FP16-SDPA fallback in flashinfer_cache.py!", flush=True)

# 2. Run 40 continuous overlapping frames of official `apartment` walkthrough
FRAMES_DIR = Path("/content/apt40_frames")
OUT_DIR = Path("/content/outputs/apt40_seq")
GLB_PATH = Path("/content/outputs/lingbot_apartment_40f_crisp.glb")
PREVIEW_PNG = Path("/content/outputs/lingbot_apartment_40f_preview.png")

if FRAMES_DIR.exists():
    shutil.rmtree(FRAMES_DIR)
FRAMES_DIR.mkdir(parents=True, exist_ok=True)
if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)

mp4_path = hf_hub_download(
    repo_id="robbyant/lingbot-v2-space",
    repo_type="space",
    filename="examples_cache/apartment/preview.mp4",
    token=False,
)
cap = cv2.VideoCapture(mp4_path)
total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 480
pick_ids = set(np.linspace(0, min(total_f - 1, 240), 40, dtype=int).tolist())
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
print(f"[1/3] Extracted {saved} overlapping frames (from first 240 frames)!", flush=True)

t0 = time.perf_counter()
proc = subprocess.run(
    [sys.executable, str(REPO / "infer.py"), "--images", str(FRAMES_DIR), "--output", str(OUT_DIR), "--no-compile"],
    cwd=str(REPO),
    capture_output=True,
    text=True,
)
elapsed = time.perf_counter() - t0
print(f"[2/3] 40-frame infer.py exit={proc.returncode} in {elapsed:.1f}s ({saved/max(elapsed,0.1):.2f} fps)", flush=True)
if proc.stdout:
    print("STDOUT:", proc.stdout[-1500:], flush=True)
if proc.stderr:
    print("STDERR:", proc.stderr[-1500:], flush=True)
if proc.returncode != 0:
    raise RuntimeError(f"infer.py failed ({proc.returncode})")

# 3. Export CRISP GLB with official `conf >= 1.5` + depth-edge gradient filter (removes flying boundary pixels!)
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
        # Depth discontinuity filter (removes stretched flying edges between foreground & background!)
        gy, gx = np.gradient(d)
        rel_grad = np.hypot(gx, gy) / np.maximum(d, 0.1)
        stride = 2
        ys, xs = np.mgrid[0:H:stride, 0:W:stride]
        ds = d[0:H:stride, 0:W:stride]
        gs = rel_grad[0:H:stride, 0:W:stride]
        mask = np.isfinite(ds) & (ds > 0.15) & (ds < 12.0) & (gs < 0.08)
        if conf is not None:
            cs = conf[f_i][0:H:stride, 0:W:stride]
            mask &= cs >= 1.5  # Official demo.py default confidence threshold!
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
print(f"[3/3] 40-frame CRISP points: {len(pts):,} | Cameras: {len(cams)} | NPZ chunks: {len(npz_files)}", flush=True)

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
ax0.set_title("Input Frame 0 (Apartment)")
ax0.axis("off")

for sp, (elev, azim, title) in enumerate([(25, -55, "40-Frame 3D Perspective (conf>=1.5)"), (85, -90, "40-Frame Top-Down Floorplan")], 2):
    ax = fig.add_subplot(1, 3, sp, projection="3d")
    ax.scatter(p_sub[:, 0], p_sub[:, 2], -p_sub[:, 1], c=c_sub, s=0.8, alpha=0.9)
    ax.plot(cams[:, 0], cams[:, 2], -cams[:, 1], color="red", linewidth=2.2, marker="o", markersize=3, label="40-frame path")
    ax.legend(loc="upper right", fontsize=8)
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title)
    ax.set_xlabel("X"); ax.set_ylabel("Z"); ax.set_zlabel("-Y")

fig.suptitle(f"LingBot-Map 2.0 on T4 (Patched FP16-SDPA) — 40 Continuous Frames ({len(pts):,} pts, {elapsed:.1f}s)", fontweight="bold")
fig.tight_layout()
fig.savefig(str(PREVIEW_PNG))
print(f"SAVED PREVIEW: {PREVIEW_PNG}", flush=True)
