"""Extract real machine layout (world-space bounding boxes) and optional OBJ meshes
from `centrale-beton.glb` (SketchUp-converted concrete batching plant) for CoppeliaSim.

Zero extra dependencies beyond `numpy`. Converts glTF Y-up coordinates to
CoppeliaSim Z-up coordinates `(x, -z, y)` and places plant ground at `z = 0`.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

DEFAULT_GLB = Path(r"E:\03_Thesis\webservice\web\public\models\centrale-beton.glb")
OUT_DIR = Path(__file__).resolve().parent / "assets"

# Exact glTF root node indices from E:\03_Thesis\webservice\web\src\lib\plantModel.ts
PLANT_PARTS = {
    "skip_hoist": [15],
    "mixer": [18],
    "weigh_hopper": [117],
    "liquid_tank_2": [241],
    "blower": [868],
    "aggregate_belt": [2138],
    "aggregate_bin_4": [3174],
    "belt_conveyor_2": [3462],
    "aggregate_bin_3": [4491],
    "aggregate_bin_2": [4825],
    "aggregate_bin_1": [5113],
    "belt_conveyor_1": [5447],
    "cement_silo_3": [8109],
    "cement_silo_4": [8317],
    "cement_silo_1": [8403],
    "cement_silo_2": [8489],
}

COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _parse_glb(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    magic, version, _length = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF":
        raise ValueError(f"Not a valid GLB file: {path}")
    pos = 12
    json_chunk = None
    bin_chunk = b""
    while pos < len(raw):
        clen, ctype = struct.unpack_from("<I4s", raw, pos)
        cdata = raw[pos + 8 : pos + 8 + clen]
        if ctype == b"JSON":
            json_chunk = json.loads(cdata.decode("utf-8"))
        elif ctype == b"BIN\x00":
            bin_chunk = cdata
        pos += 8 + clen
    if json_chunk is None:
        raise ValueError("Missing JSON chunk in GLB")
    return json_chunk, bin_chunk


def _node_local_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4, dtype=np.float64)
    if "scale" in node:
        sx, sy, sz = node["scale"]
        m = m @ np.diag([sx, sy, sz, 1.0])
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        r = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float64,
        )
        m = r @ m
    if "translation" in node:
        t = np.eye(4, dtype=np.float64)
        t[:3, 3] = node["translation"]
        m = t @ m
    return m


def _read_accessor(gltf: dict, bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(COMP_DTYPE[acc["componentType"]])
    n_comp = TYPE_COUNT[acc["type"]]
    count = acc["count"]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 0)
    elem_bytes = dtype.itemsize * n_comp
    if stride in (0, elem_bytes):
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * n_comp, offset=offset)
        return arr.reshape(count, n_comp) if n_comp > 1 else arr.copy()
    out = np.empty((count, n_comp), dtype=dtype)
    for i in range(count):
        base = offset + i * stride
        out[i] = np.frombuffer(bin_data, dtype=dtype, count=n_comp, offset=base)
    return out


def _compute_world_matrices(gltf: dict) -> list[np.ndarray]:
    nodes = gltf.get("nodes", [])
    world = [np.eye(4, dtype=np.float64) for _ in nodes]
    scene_idx = gltf.get("scene", 0)
    roots = gltf["scenes"][scene_idx].get("nodes", [])

    def dfs(idx: int, parent_m: np.ndarray) -> None:
        w = parent_m @ _node_local_matrix(nodes[idx])
        world[idx] = w
        for ch in nodes[idx].get("children", []):
            dfs(ch, w)

    for r in roots:
        dfs(r, np.eye(4, dtype=np.float64))
    return world


def _collect_subtree(nodes: list[dict], roots: list[int]) -> list[int]:
    out: list[int] = []
    stack = list(roots)
    while stack:
        cur = stack.pop()
        out.append(cur)
        stack.extend(nodes[cur].get("children", []))
    return out


def _gltf_yup_to_coppelia_zup(pts: np.ndarray) -> np.ndarray:
    # glTF: +X right, +Y up, +Z forward -> CoppeliaSim: +X right, +Y forward, +Z up
    out = np.empty_like(pts)
    out[:, 0] = pts[:, 0]
    out[:, 1] = -pts[:, 2]
    out[:, 2] = pts[:, 1]
    return out


NORM_DIV = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}


def _mesh_points_world(gltf: dict, bin_data: bytes, world: list[np.ndarray],
                       node_indices: list[int], max_pts: int = 8000) -> np.ndarray:
    nodes = gltf["nodes"]
    meshes = gltf["meshes"]
    chunks = []
    for nidx in node_indices:
        midx = nodes[nidx].get("mesh")
        if midx is None:
            continue
        w = world[nidx]
        for prim in meshes[midx].get("primitives", []):
            pos_acc = prim.get("attributes", {}).get("POSITION")
            if pos_acc is None:
                continue
            acc = gltf["accessors"][pos_acc]
            div = NORM_DIV.get(acc["componentType"], 1.0) if acc.get("normalized") else 1.0
            # Use exact accessor min/max corners (works even with EXT_meshopt_compression)
            if "min" in acc and "max" in acc:
                mn = np.array(acc["min"], dtype=np.float64) / div
                mx = np.array(acc["max"], dtype=np.float64) / div
                corners = np.array(
                    [[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])],
                    dtype=np.float64,
                )
            else:
                pts = _read_accessor(gltf, bin_data, pos_acc).astype(np.float64) / div
                step = max(1, len(pts) // max_pts)
                corners = pts[::step]
            hom = np.hstack([corners, np.ones((len(corners), 1))])
            wpts = (hom @ w.T)[:, :3]
            chunks.append(wpts)
    if not chunks:
        return np.zeros((0, 3), dtype=np.float64)
    return _gltf_yup_to_coppelia_zup(np.vstack(chunks))


def _export_part_obj(gltf: dict, bin_data: bytes, world: list[np.ndarray],
                     node_indices: list[int], origin_shift: np.ndarray,
                     scale: float, out_obj: Path) -> tuple[int, int]:
    nodes = gltf["nodes"]
    meshes = gltf["meshes"]
    v_offset = 1
    total_v = 0
    total_f = 0
    with out_obj.open("w", encoding="utf-8") as f:
        f.write(f"# Exported from centrale-beton.glb for CoppeliaSim (Z-up, scale={scale:.4f})\n")
        for nidx in node_indices:
            midx = nodes[nidx].get("mesh")
            if midx is None:
                continue
            w = world[nidx]
            for prim in meshes[midx].get("primitives", []):
                pos_acc = prim.get("attributes", {}).get("POSITION")
                if pos_acc is None:
                    continue
                pts = _read_accessor(gltf, bin_data, pos_acc).astype(np.float64)
                hom = np.hstack([pts, np.ones((len(pts), 1))])
                wpts = _gltf_yup_to_coppelia_zup((hom @ w.T)[:, :3])
                wpts = (wpts - origin_shift) * scale
                for vx, vy, vz in wpts:
                    f.write(f"v {vx:.4f} {vy:.4f} {vz:.4f}\n")
                if "indices" in prim:
                    idx = _read_accessor(gltf, bin_data, prim["indices"]).reshape(-1)
                    tris = idx.reshape(-1, 3) + v_offset
                else:
                    tris = np.arange(len(wpts), dtype=np.int64).reshape(-1, 3) + v_offset
                for a, b, c in tris:
                    f.write(f"f {a} {b} {c}\n")
                v_offset += len(wpts)
                total_v += len(wpts)
                total_f += len(tris)
    return total_v, total_f


def export_layout(glb_path: Path, out_dir: Path, target_span_m: float = 18.0,
                  export_obj: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    gltf, bin_data = _parse_glb(glb_path)
    world = _compute_world_matrices(gltf)
    nodes = gltf["nodes"]

    mapped_nodes = sorted({i for roots in PLANT_PARTS.values() for i in _collect_subtree(nodes, roots)})
    all_pts = _mesh_points_world(gltf, bin_data, world, mapped_nodes)
    # Trim extreme outlier vertices (SketchUp exports occasionally have far helper geometry)
    gmin = np.percentile(all_pts, 0.5, axis=0)
    gmax = np.percentile(all_pts, 99.5, axis=0)
    raw_size = gmax - gmin
    max_xy = float(max(raw_size[0], raw_size[1]))
    # Normalize SketchUp units to realistic ~18m batching plant span
    scale = target_span_m / max_xy if max_xy > 40.0 or max_xy < 2.0 else 1.0
    origin_shift = np.array([(gmin[0] + gmax[0]) / 2.0, (gmin[1] + gmax[1]) / 2.0, gmin[2]])

    layout = {
        "source_glb": str(glb_path),
        "raw_extent_units": [round(float(x), 3) for x in raw_size],
        "scale_to_meters": float(f"{scale:.9g}"),
        "plant_size_m": [round(float(x * scale), 3) for x in raw_size],
        "parts": {},
    }

    obj_dir = out_dir / "obj_parts"
    if export_obj:
        obj_dir.mkdir(parents=True, exist_ok=True)

    for name, roots in PLANT_PARTS.items():
        sub = _collect_subtree(nodes, roots)
        pts = _mesh_points_world(gltf, bin_data, world, sub)
        if len(pts) == 0:
            continue
        pts_m = (pts - origin_shift) * scale
        mn = pts_m.min(axis=0)
        mx = pts_m.max(axis=0)
        center = (mn + mx) / 2.0
        size = mx - mn
        entry = {
            "gltf_roots": roots,
            "node_count": len(sub),
            "min_m": [round(float(x), 3) for x in mn],
            "max_m": [round(float(x), 3) for x in mx],
            "center_m": [round(float(x), 3) for x in center],
            "size_m": [round(float(x), 3) for x in size],
        }
        if export_obj:
            obj_path = obj_dir / f"{name}.obj"
            nv, nf = _export_part_obj(gltf, bin_data, world, sub, origin_shift, scale, obj_path)
            entry["obj_file"] = str(obj_path)
            entry["obj_vertices"] = nv
            entry["obj_faces"] = nf
        layout["parts"][name] = entry

    out_json = out_dir / "plant_layout.json"
    out_json.write_text(json.dumps(layout, indent=2), encoding="utf-8")
    return layout


def main() -> None:
    p = argparse.ArgumentParser(description="Extract CoppeliaSim layout/OBJ from centrale-beton.glb")
    p.add_argument("--glb", type=Path, default=DEFAULT_GLB)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    p.add_argument("--span-m", type=float, default=18.0, help="Target plant XY span in meters")
    p.add_argument("--export-obj", action="store_true", help="Also export per-machine .obj visual meshes")
    args = p.parse_args()

    layout = export_layout(args.glb, args.out, target_span_m=args.span_m, export_obj=args.export_obj)
    print(f"Plant raw extent: {layout['raw_extent_units']} -> scaled {layout['plant_size_m']} m (x{layout['scale_to_meters']})")
    for name, info in layout["parts"].items():
        c = info["center_m"]
        s = info["size_m"]
        extra = f" | OBJ {info['obj_faces']} tris" if "obj_faces" in info else ""
        print(f"  {name:18s} center=({c[0]:6.2f}, {c[1]:6.2f}, {c[2]:5.2f}) size=({s[0]:5.2f}, {s[1]:5.2f}, {s[2]:5.2f}){extra}")
    print(f"Saved: {args.out / 'plant_layout.json'}")


if __name__ == "__main__":
    main()
