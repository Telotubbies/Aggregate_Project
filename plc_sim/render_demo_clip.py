"""Render a side-by-side Virtual Commissioning Demo MP4 combining:
  - Left:  Real YOLO26-seg prediction overlay video (`5d81688a` Gravel -> `32842c3f` Mixed Fail-Safe)
  - Right: Real-time synchronized IEC 61131-3 PLC Coils, Plant Physics Schematic (Bins, Gates,
           Belts, In-Flight Mass, Weigh Hopper Load Cell vs 500 kg Target, Tower Lamps)

Output: `plc_sim/results/demo_virtual_commissioning.mp4`
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from run_experiments import load_clip, simulate_run
from tags import ControlMode, FaultCode, MaterialState, PlcStep

ROOT = Path(__file__).resolve().parent
TEMPORAL_DIR = ROOT.parent / "implement" / "research" / "outputs" / "04_holdout" / "temporal"
OUT_MP4 = ROOT / "results" / "demo_virtual_commissioning.mp4"


def draw_panel(w: int, h: int, title: str, tr: dict, idx: int, target_kg: int = 500) -> np.ndarray:
    img = np.full((h, w, 3), (248, 246, 244), dtype=np.uint8)

    t = tr["t"][idx]
    hop = tr["hopper_kg"][idx]
    inf = tr["inflight_kg"][idx]
    gg = tr["gate_g"][idx]
    gs = tr["gate_s"][idx]
    cg = tr["cmd_g"][idx]
    cs = tr["cmd_s"][idx]
    alarm = tr["alarm"][idx]
    step_name = PlcStep(tr["step"][idx]).name
    fault_name = FaultCode(tr["fault"][idx]).name
    ai_name = MaterialState(tr["ai_state"][idx]).name

    # Header bar
    cv2.rectangle(img, (0, 0), (w, 46), (46, 32, 20), -1)
    cv2.putText(img, title, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"t = {t:5.2f}s", (w - 115, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (140, 230, 255), 2, cv2.LINE_AA)

    # Status strip
    st_col = (56, 56, 217) if alarm else ((76, 168, 30) if step_name != "IDLE" else (120, 120, 120))
    cv2.rectangle(img, (14, 58), (w - 14, 96), st_col, -1)
    cv2.putText(
        img,
        f"PLC STEP: {step_name}   |   FAULT: {fault_name}   |   AI: {ai_name}",
        (24, 83),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Bin 1 Gravel & Bin 2 Sand
    cv2.rectangle(img, (35, 125), (175, 215), (120, 125, 132), -1)
    cv2.rectangle(img, (35, 125), (175, 215), (60, 65, 72), 2)
    cv2.putText(img, "BIN 1: GRAVEL", (47, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.rectangle(img, (210, 125), (350, 215), (65, 168, 217), -1)
    cv2.rectangle(img, (210, 125), (350, 215), (40, 110, 155), 2)
    cv2.putText(img, "BIN 2: SAND", (228, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    # Sliding Gates (visual position reflects real pneumatic stroke 0..1)
    gx = int(60 - 38 * gg)
    cv2.rectangle(img, (gx, 218), (gx + 90, 234), (76, 168, 30) if cg else (56, 56, 217), -1)
    cv2.putText(img, f"G1:{gg*100:3.0f}%", (48, 252), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 40, 40), 1, cv2.LINE_AA)

    sx = int(235 + 38 * gs)
    cv2.rectangle(img, (sx, 218), (sx + 90, 234), (76, 168, 30) if cs else (56, 56, 217), -1)
    cv2.putText(img, f"G2:{gs*100:3.0f}%", (245, 252), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 40, 40), 1, cv2.LINE_AA)

    # Belts & In-flight Mass bar
    belt_on = tr["step"][idx] in (PlcStep.OPENING_GATE, PlcStep.FEEDING, PlcStep.DRAINING_BELT)
    bcol = (217, 111, 30) if belt_on else (82, 69, 58)
    cv2.rectangle(img, (30, 266), (390, 294), bcol, -1)
    cv2.putText(img, f"CONVEYOR BELT  |  In-Flight: {inf:5.1f} kg", (45, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

    # Weigh Hopper gauge (right side of schematic)
    hx1, hy1, hx2, hy2 = 425, 130, 595, 294
    cv2.rectangle(img, (hx1, hy1), (hx2, hy2), (235, 240, 245), -1)
    fill_frac = min(1.0, hop / 600.0)
    fh = int((hy2 - hy1 - 4) * fill_frac)
    if fh > 0:
        cv2.rectangle(img, (hx1 + 2, hy2 - 2 - fh), (hx2 - 2, hy2 - 2), (217, 111, 30), -1)
    # 500 kg target line
    ty = hy2 - 2 - int((hy2 - hy1 - 4) * (target_kg / 600.0))
    cv2.line(img, (hx1 - 6, ty), (hx2 + 6, ty), (40, 150, 40), 2)
    cv2.rectangle(img, (hx1, hy1), (hx2, hy2), (180, 100, 30), 2)
    cv2.putText(img, "WEIGH HOPPER", (442, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 80, 20), 2, cv2.LINE_AA)
    cv2.putText(img, f"{hop:5.1f} kg", (450, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 30, 45), 2, cv2.LINE_AA)
    cv2.putText(img, "Target 500kg", (452, ty - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 130, 30), 1, cv2.LINE_AA)

    # Live Hopper Load-Cell Mini Plot (bottom half)
    px1, py1, px2, py2 = 35, 325, w - 30, h - 35
    cv2.rectangle(img, (px1, py1), (px2, py2), (255, 255, 255), -1)
    cv2.rectangle(img, (px1, py1), (px2, py2), (180, 190, 200), 1)
    cv2.putText(img, "Live Weigh Hopper Mass (kg) - S2 Vision-Adaptive Beverloo PLC", (px1 + 8, py1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.47, (50, 60, 75), 1, cv2.LINE_AA)
    t_max = max(12.0, tr["t"][-1])
    y_tgt = py2 - int((py2 - py1 - 24) * (target_kg / 600.0))
    cv2.line(img, (px1 + 2, y_tgt), (px2 - 2, y_tgt), (70, 175, 70), 1)

    pts = []
    for j in range(idx + 1):
        xj = px1 + int((px2 - px1 - 6) * (tr["t"][j] / t_max)) + 3
        yj = py2 - int((py2 - py1 - 24) * min(1.0, tr["hopper_kg"][j] / 600.0)) - 2
        pts.append((xj, yj))
    if len(pts) >= 2:
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, (217, 111, 30), 2, cv2.LINE_AA)

    # Stack tower lamps
    cv2.circle(img, (w - 30, 155), 14, (40, 40, 240) if alarm else (70, 70, 95), -1)
    cv2.circle(img, (w - 30, 195), 14, (60, 210, 80) if not alarm else (60, 90, 65), -1)

    return img


def append_segment(writer: cv2.VideoWriter, clip: str, title: str, max_s: float, fps: int = 20) -> None:
    seq = load_clip(clip)
    _summary, tr = simulate_run(
        f"demo_{clip}",
        ControlMode.S2_VISION_ADAPTIVE,
        lambda t, k: (seq[min(len(seq) - 1, int(t * 10))], 0.92, k + 1),
        max_s=max_s,
        dt=1.0 / fps,
    )
    cap = cv2.VideoCapture(str(TEMPORAL_DIR / f"pred_overlay_{clip}.mp4"))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0

    lw, lh = 640, 480
    rw, rh = 640, 480
    last_frame = np.zeros((lh, lw, 3), dtype=np.uint8)

    for i in range(len(tr["t"])):
        t_s = tr["t"][i]
        target_f = int(t_s * vid_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
        ok, frame = cap.read()
        if ok:
            last_frame = cv2.resize(frame, (lw, lh))
        left = last_frame.copy()
        cv2.rectangle(left, (0, 0), (lw, 46), (20, 28, 38), -1)
        cv2.putText(left, f"YOLO26-seg Camera Feed ({clip})", (14, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        right = draw_panel(rw, rh, title, tr, i)
        combined = np.hstack([left, right])
        writer.write(combined)
    cap.release()


def main() -> None:
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT_MP4), fourcc, 20.0, (1280, 480))
    try:
        append_segment(writer, "5d81688a", "Case 1: Gravel Batch (S2 Adaptive)", max_s=19.0, fps=20)
        append_segment(writer, "32842c3f", "Case 2: Mixed Material Fail-Safe", max_s=6.0, fps=20)
    finally:
        writer.release()
    mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"Rendered demo clip: {OUT_MP4} ({mb:.2f} MB)")


if __name__ == "__main__":
    main()
