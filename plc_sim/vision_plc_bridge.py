"""Vision AI -> OpenPLC / Soft-PLC Modbus TCP Bridge.

Streams YOLO26-seg temporal material-state decisions into PLC registers:
  - %MW0 (HR 1024): AI_Material_State (0=NONE, 1=GRAVEL, 2=SAND, 3=MIXED, 4=AMBIGUOUS)
  - %MW1 (HR 1025): AI_Confidence     (0..1000)
  - %MW2 (HR 1026): AI_Heartbeat      (rolling uint16 counter for PLC Watchdog)

Modes:
  --mode replay    Streams real YOLO26 predictions from `outputs/04_holdout/temporal/pred_states_<clip>.csv`
                   (works smoothly on AMD/CPU with optional OpenCV video window `--show`).
  --mode scenario  Deterministic test scenarios (`gravel`, `sand`, `mixed`, `watchdog_freeze`) for
                   Virtual Commissioning verification & fault-injection demos.
  --mode live      Runs live Ultralytics YOLO26-seg `.pt` inference on a video or webcam.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from pymodbus.client import ModbusTcpClient

from tags import (
    HR_AI_MATERIAL_STATE,
    MODBUS_HOST,
    MODBUS_PORT,
    MaterialState,
)

TEMPORAL_DIR = Path(__file__).resolve().parents[1] / "implement" / "research" / "outputs" / "04_holdout" / "temporal"

STATE_MAP = {
    "none": MaterialState.NONE,
    "gravel": MaterialState.GRAVEL,
    "sand": MaterialState.SAND,
    "mixed": MaterialState.MIXED,
    "ambiguous": MaterialState.AMBIGUOUS,
}


def _write_vision_regs(client: ModbusTcpClient, state: int, conf_0_1: float, hb: int) -> None:
    conf_int = max(0, min(1000, int(round(conf_0_1 * 1000.0))))
    client.write_registers(address=HR_AI_MATERIAL_STATE, values=[int(state), conf_int, hb & 0xFFFF])


def run_replay(client: ModbusTcpClient, clip: str, show: bool, speed: float, duration_s: float | None) -> None:
    csv_path = TEMPORAL_DIR / f"pred_states_{clip}.csv"
    mp4_path = TEMPORAL_DIR / f"pred_overlay_{clip}.mp4"
    if not csv_path.exists():
        raise FileNotFoundError(f"Prediction CSV not found: {csv_path}")

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    cap = None
    cv2 = None
    if show and mp4_path.exists():
        import cv2 as _cv2

        cv2 = _cv2
        cap = cv2.VideoCapture(str(mp4_path))

    print(f"[VisionBridge:replay] Clip={clip} ({len(rows)} frames) -> Modbus {client.comm_params.host}:{client.comm_params.port}")
    t0 = time.perf_counter()
    hb = 1
    try:
        for row in rows:
            target_t = float(row["t_s"]) / max(0.1, speed)
            if duration_s is not None and (time.perf_counter() - t0) >= duration_s:
                break
            while (time.perf_counter() - t0) < target_t:
                time.sleep(0.01)

            st_str = row.get("state_smoothed", "none").strip().lower()
            st_enum = STATE_MAP.get(st_str, MaterialState.AMBIGUOUS)
            s_g = float(row.get("S_gravel", 0.0))
            s_s = float(row.get("S_sand", 0.0))
            conf = min(1.0, max(s_g, s_s) * 4.0) if st_enum in (MaterialState.GRAVEL, MaterialState.SAND) else 0.5
            hb = (hb + 1) & 0xFFFF
            _write_vision_regs(client, st_enum, conf, hb)

            if cap is not None and cv2 is not None:
                ok, frame = cap.read()
                if ok:
                    cv2.putText(
                        frame,
                        f"PLC TX: {st_enum.name} ({conf*100:.0f}%) HB={hb}",
                        (16, 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 255, 0) if st_enum in (1, 2) else (0, 0, 255),
                        2,
                    )
                    cv2.imshow(f"Vision AI -> PLC ({clip})", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        if cap is not None and cv2 is not None:
            cap.release()
            cv2.destroyAllWindows()


def run_scenario(client: ModbusTcpClient, scenario: str, duration_s: float) -> None:
    print(f"[VisionBridge:scenario] Running '{scenario}' for {duration_s:.1f}s -> Modbus {client.comm_params.host}:{client.comm_params.port}")
    t0 = time.perf_counter()
    hb = 1
    while (time.perf_counter() - t0) < duration_s:
        elapsed = time.perf_counter() - t0
        if scenario == "gravel":
            hb = (hb + 1) & 0xFFFF
            _write_vision_regs(client, MaterialState.GRAVEL, 0.94, hb)
        elif scenario == "sand":
            hb = (hb + 1) & 0xFFFF
            _write_vision_regs(client, MaterialState.SAND, 0.89, hb)
        elif scenario == "mixed":
            hb = (hb + 1) & 0xFFFF
            # Start with gravel for 2.0s then inject MIXED contamination fault!
            st = MaterialState.GRAVEL if elapsed < 2.0 else MaterialState.MIXED
            _write_vision_regs(client, st, 0.78, hb)
        elif scenario == "watchdog_freeze":
            # Stop incrementing heartbeat after 1.0s to trigger PLC 2.0s Watchdog!
            if elapsed < 1.0:
                hb = (hb + 1) & 0xFFFF
            _write_vision_regs(client, MaterialState.GRAVEL, 0.90, hb)
        time.sleep(0.1)


def run_live(client: ModbusTcpClient, video: str, weights: Path, show: bool) -> None:
    import cv2
    from ultralytics import YOLO

    model = YOLO(str(weights))
    src = int(video) if video.isdigit() else video
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {video}")

    hb = 1
    print(f"[VisionBridge:live] Model={weights.name} Source={video}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = model.predict(frame, imgsz=640, conf=0.25, verbose=False)[0]
            h, w = frame.shape[:2]
            s_g = 0.0
            s_s = 0.0
            if res.masks is not None:
                for cls_id, cf, mask in zip(
                    res.boxes.cls.cpu().numpy().astype(int),
                    res.boxes.conf.cpu().numpy(),
                    res.masks.data.cpu().numpy(),
                ):
                    area = float((mask > 0.5).mean())
                    if cls_id == 0:
                        s_g += float(cf) * area
                    elif cls_id == 1:
                        s_s += float(cf) * area
            has_g = s_g >= 0.014
            has_s = s_s >= 0.004
            if has_g and has_s:
                st = MaterialState.MIXED
            elif has_g:
                st = MaterialState.GRAVEL
            elif has_s:
                st = MaterialState.SAND
            else:
                st = MaterialState.NONE

            hb = (hb + 1) & 0xFFFF
            _write_vision_regs(client, st, min(1.0, max(s_g, s_s) * 4.0), hb)

            if show:
                vis = res.plot()
                cv2.putText(vis, f"PLC TX: {st.name} HB={hb}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.imshow("Vision AI Live -> PLC", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()


def main() -> None:
    p = argparse.ArgumentParser(description="YOLO26 Vision AI -> PLC Modbus TCP Bridge")
    p.add_argument("--mode", choices=("replay", "scenario", "live"), default="replay")
    p.add_argument("--host", default=MODBUS_HOST)
    p.add_argument("--port", type=int, default=MODBUS_PORT)
    p.add_argument("--clip", default="5d81688a", help="Clip ID for replay: 0a48349e (sand), 5d81688a (gravel), 32842c3f (mixed)")
    p.add_argument("--scenario", choices=("gravel", "sand", "mixed", "watchdog_freeze"), default="gravel")
    p.add_argument("--video", default="0", help="Video path or webcam index for --mode live")
    p.add_argument("--weights", type=Path, default=Path("implement/research/weights/yolo26n-seg.pt"))
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--duration", type=float, default=20.0)
    p.add_argument("--show", action="store_true", help="Display OpenCV annotated video window")
    args = p.parse_args()

    client = ModbusTcpClient(host=args.host, port=args.port, timeout=2.0)
    if not client.connect():
        raise ConnectionError(f"Cannot connect to PLC Modbus TCP at {args.host}:{args.port}")
    try:
        if args.mode == "replay":
            run_replay(client, args.clip, args.show, args.speed, args.duration)
        elif args.mode == "scenario":
            run_scenario(client, args.scenario, args.duration)
        else:
            run_live(client, args.video, args.weights, args.show)
    finally:
        client.close()


if __name__ == "__main__":
    main()
