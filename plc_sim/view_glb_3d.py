"""Interactive WebGL 3D Viewer (Viser-style) for LingBot-Map 2.0 `.glb` Point Clouds.

Serves local Three.js directly from `E:\\03_Thesis\\webservice\\web\\node_modules\\three`
(zero CDN required, instant 60 FPS) with OrbitControls, Point Size slider,
model switcher, and OpenCV->Three.js Y-up orientation fix.
"""
from __future__ import annotations

from pathlib import Path
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

RESULTS_DIR = Path(__file__).resolve().parent / "results"
THREE_DIR = Path(r"E:\03_Thesis\webservice\web\node_modules\three")

app = FastAPI(title="LingBot-Map 2.0 Interactive 3D Viewer")
app.mount("/files", StaticFiles(directory=str(RESULTS_DIR)), name="files")
app.mount("/three", StaticFiles(directory=str(THREE_DIR)), name="three")

HTML = """<!doctype html>
<html lang="th">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>LingBot-Map 2.0 — Interactive 3D Viewer</title>
<style>
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
  html, body { margin: 0; width: 100%; height: 100%; overflow: hidden; background: #10141c; color: #eef2f7; }
  #canvas-wrap { width: 100%; height: 100%; }
  #hud {
    position: fixed; top: 14px; left: 14px; z-index: 10;
    background: rgba(16, 22, 32, 0.88); backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.14); border-radius: 12px;
    padding: 14px 16px; width: 320px; box-shadow: 0 10px 30px rgba(0,0,0,0.45);
  }
  #hud h1 { margin: 0 0 10px; font-size: 14px; font-weight: 700; letter-spacing: 0.3px; color: #6ec1ff; }
  label { display: block; font-size: 11px; color: #9eb0c4; margin: 8px 0 4px; text-transform: uppercase; }
  select, input[type=range] { width: 100%; }
  select {
    background: #1b2433; color: #fff; border: 1px solid #324156;
    border-radius: 6px; padding: 6px 8px; font-size: 12px;
  }
  .row { display: flex; gap: 6px; margin-top: 10px; }
  button {
    flex: 1; background: #223045; color: #fff; border: 1px solid #394d69;
    border-radius: 6px; padding: 6px 8px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  button:hover { background: #2d4261; }
  #meta { margin-top: 10px; font-size: 11px; color: #b7c6d8; line-height: 1.5; font-family: Consolas, monospace; }
  #hint {
    position: fixed; bottom: 12px; left: 50%; transform: translateX(-50%);
    background: rgba(16, 22, 32, 0.78); padding: 6px 14px; border-radius: 999px;
    font-size: 12px; color: #c8d5e5; border: 1px solid rgba(255,255,255,0.12);
  }
</style>
<script type="importmap">
{
  "imports": {
    "three": "/three/build/three.module.js",
    "three/addons/": "/three/examples/jsm/"
  }
}
</script>
</head>
<body>
<div id="canvas-wrap"></div>
<div id="hud">
  <h1>LingBot-Map 2.0 — 3D Viewer</h1>
  <label>Select 3D Model (.glb)</label>
  <select id="model-select">
    <option value="lingbot_apartment_40f_crisp.glb">1. Apartment 40-Frame CRISP (400k pts, 6.4 MB)</option>
    <option value="lingbot_5d81688a.glb">2. Gravel Truck 5d81688a (221k pts, 3.5 MB)</option>
    <option value="lingbot_cab_3floor.glb">3. CAB 3-Floor 8-Frame (226k pts, 3.6 MB)</option>
    <option value="lingbot_cab_3floor_40f_crisp.glb">4. CAB 3-Floor 40-Frame Filtered (46k pts)</option>
  </select>

  <label>Point Size: <span id="ps-val">0.014</span></label>
  <input id="point-size" type="range" min="0.003" max="0.045" step="0.001" value="0.014" />

  <div class="row">
    <button id="btn-reset">Reset View</button>
    <button id="btn-top">Top-Down</button>
    <button id="btn-bg">Light / Dark</button>
  </div>
  <div id="meta">Loading 3D scene...</div>
</div>
<div id="hint">Left-drag: Rotate · Right-drag: Pan · Scroll: Zoom</div>

<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const wrap = document.getElementById('canvas-wrap');
const metaEl = document.getElementById('meta');
const selEl = document.getElementById('model-select');
const psEl = document.getElementById('point-size');
const psValEl = document.getElementById('ps-val');

const scene = new THREE.Scene();
let darkBg = true;
scene.background = new THREE.Color(0x10141c);

const camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.01, 200);
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
wrap.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;

const grid = new THREE.GridHelper(6, 24, 0x334455, 0x1e2836);
scene.add(grid);

const loader = new GLTFLoader();
let currentGroup = null;
let pointMats = [];
let currentRadius = 1.5;

function setView(mode) {
  const r = currentRadius;
  if (mode === 'top') {
    camera.position.set(0, r * 2.1, 0.01);
  } else {
    camera.position.set(r * 1.15, r * 0.75, r * 1.35);
  }
  controls.target.set(0, 0, 0);
  controls.update();
}

function loadModel(filename) {
  metaEl.textContent = `Loading ${filename}...`;
  if (currentGroup) {
    scene.remove(currentGroup);
    currentGroup = null;
    pointMats = [];
  }
  loader.load(`/files/${filename}`, (gltf) => {
    const root = new THREE.Group();
    const obj = gltf.scene;
    // OpenCV (+X right, +Y down, +Z forward) -> Three.js (+X right, +Y up, -Z forward)
    obj.rotation.x = Math.PI;
    root.add(obj);

    let totalPts = 0;
    const size = parseFloat(psEl.value);
    obj.traverse((child) => {
      if (child.isPoints) {
        totalPts += child.geometry.attributes.position.count;
        const mat = new THREE.PointsMaterial({
          size,
          vertexColors: true,
          sizeAttenuation: true,
        });
        child.material = mat;
        pointMats.push(mat);
      }
    });

    // Center model at origin and place bottom on grid y=0
    const box = new THREE.Box3().setFromObject(root);
    const center = box.getCenter(new THREE.Vector3());
    const sz = box.getSize(new THREE.Vector3());
    obj.position.sub(center);
    grid.position.y = -sz.y / 2;

    currentRadius = Math.max(0.5, sz.length() * 0.55);
    currentGroup = root;
    scene.add(root);
    setView('persp');
    metaEl.innerHTML =
      `File: ${filename}<br>` +
      `Points: ${totalPts.toLocaleString()}<br>` +
      `Extent: ${sz.x.toFixed(2)} x ${sz.y.toFixed(2)} x ${sz.z.toFixed(2)}`;
  }, undefined, (err) => {
    metaEl.textContent = `Error loading ${filename}: ${err}`;
  });
}

selEl.addEventListener('change', () => loadModel(selEl.value));
psEl.addEventListener('input', () => {
  const v = parseFloat(psEl.value);
  psValEl.textContent = v.toFixed(3);
  pointMats.forEach((m) => { m.size = v; });
});
document.getElementById('btn-reset').addEventListener('click', () => setView('persp'));
document.getElementById('btn-top').addEventListener('click', () => setView('top'));
document.getElementById('btn-bg').addEventListener('click', () => {
  darkBg = !darkBg;
  scene.background = new THREE.Color(darkBg ? 0x10141c : 0xf2f4f8);
});
window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

loadModel(selEl.value);
(function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
})();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML


if __name__ == "__main__":
    print("[3D Viewer] Open http://127.0.0.1:8095")
    uvicorn.run(app, host="127.0.0.1", port=8095, log_level="warning")
