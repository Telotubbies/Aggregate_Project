"""Automated End-to-End Virtual Commissioning Verification Suite.

Tests the full closed loop over REAL Modbus TCP sockets:
    Vision AI Bridge  --Modbus TCP-->  IEC 61131-3 PLC  <--Modbus TCP-->  Beverloo + FIFO Plant Physics

Test Cases:
  TC1: Real YOLO26 Gravel clip (5d81688a) -> full batch cycle, 0% contamination, in-flight accuracy
  TC2: Real YOLO26 Sand clip   (0a48349e) -> full batch cycle, 0% contamination, mutual exclusion verified
  TC3: Mixed-material fault injection     -> immediate fail-safe latch (FaultCode=MIXED_MATERIAL)
  TC4: Vision heartbeat freeze            -> Watchdog trip (FaultCode=VISION_TIMEOUT)
"""
from __future__ import annotations

import csv
import threading
import time
from pathlib import Path

from pymodbus.client import ModbusTcpClient
from pymodbus.server import StartTcpServer

from process_physics import BatchingPlantPhysics
from soft_plc_server import BatchingPlcLogic, build_datastore
from tags import (
    COIL_CMD_GRAVEL_GATE,
    COIL_CMD_SAND_GATE,
    COIL_LAMP_RED_ALARM,
    FaultCode,
    HMI_BIT_AUTO_ENABLE,
    HMI_BIT_FAULT_RESET,
    HR_AI_MATERIAL_STATE,
    HR_HMI_CMD_WORD,
    HR_PLANT_SENSOR_WORD,
    HR_PLC_FAULT_CODE,
    MaterialState,
    PlcStep,
    SENSOR_BIT_ESTOP_OK,
    SENSOR_BIT_HOPPER_OVERLOAD,
    SENSOR_BIT_LS_GRAVEL_OPEN,
    SENSOR_BIT_LS_SAND_OPEN,
    SENSOR_BIT_SILO_GRAVEL_FULL,
    SENSOR_BIT_SILO_SAND_FULL,
    SENSOR_BIT_TRUCK_PRESENT,
    pack_bits,
)

TEMPORAL_DIR = Path(__file__).resolve().parents[1] / "implement" / "research" / "outputs" / "04_holdout" / "temporal"
STATE_MAP = {
    "none": MaterialState.NONE,
    "gravel": MaterialState.GRAVEL,
    "sand": MaterialState.SAND,
    "mixed": MaterialState.MIXED,
    "ambiguous": MaterialState.AMBIGUOUS,
}


def run_case(port: int, name: str, vision_fn, max_sim_s: float = 12.0, dt: float = 0.05) -> dict:
    # Speed up wall-clock 5x by advancing PLC & physics synchronously over real Modbus TCP
    context = build_datastore(target_kg=500, inflight_gravel_kg=160, inflight_sand_kg=226)
    logic = BatchingPlcLogic(target_kg=500, inflight_gravel_kg=160, inflight_sand_kg=226)
    physics = BatchingPlantPhysics()
    slave = context[0]

    # Spin up real Modbus TCP server on ephemeral port
    srv_thread = threading.Thread(
        target=StartTcpServer,
        kwargs={"context": context, "address": ("127.0.0.1", port)},
        daemon=True,
    )
    srv_thread.start()
    time.sleep(0.25)

    client = ModbusTcpClient("127.0.0.1", port=port, timeout=2.0)
    assert client.connect(), f"Failed to connect Modbus TCP on port {port}"

    mutual_exclusion_violated = False
    peak_hopper_kg = 0.0
    final_fault = 0
    final_step = 0
    batches = 0
    max_contam = 0.0
    latencies_ms: list[float] = []

    steps = int(max_sim_s / dt)
    try:
        for k in range(steps):
            sim_t = k * dt
            ai_state, ai_conf, ai_hb = vision_fn(sim_t, k)

            t0 = time.perf_counter()
            client.write_registers(
                address=HR_AI_MATERIAL_STATE,
                values=[int(ai_state), int(ai_conf * 1000), int(ai_hb) & 0xFFFF],
            )
            # Execute one deterministic PLC scan (50 ms)
            logic.scan(slave, dt)

            # Read outputs over real Modbus TCP
            coils = list(client.read_coils(address=0, count=8).bits[:8])
            tel = client.read_holding_registers(address=HR_PLC_FAULT_CODE, count=7).registers
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            if coils[COIL_CMD_GRAVEL_GATE] and coils[COIL_CMD_SAND_GATE]:
                mutual_exclusion_violated = True

            final_fault = int(tel[0])
            final_step = int(tel[1])
            batches = int(tel[3])
            active_mat = int(tel[6])

            diag = physics.step(coils, dt, expected_material=active_mat or ai_state)
            st = physics.state
            peak_hopper_kg = max(peak_hopper_kg, st.hopper_total_kg)
            max_contam = max(max_contam, st.contamination_pct)

            # Write sensors back over real Modbus TCP
            sw = pack_bits({
                SENSOR_BIT_TRUCK_PRESENT: True,
                SENSOR_BIT_LS_GRAVEL_OPEN: st.ls_gravel_open,
                SENSOR_BIT_LS_SAND_OPEN: st.ls_sand_open,
                SENSOR_BIT_SILO_GRAVEL_FULL: st.silo_gravel_full,
                SENSOR_BIT_SILO_SAND_FULL: st.silo_sand_full,
                SENSOR_BIT_HOPPER_OVERLOAD: diag["overload"],
                SENSOR_BIT_ESTOP_OK: True,
            })
            client.write_registers(
                address=HR_PLANT_SENSOR_WORD,
                values=[
                    sw,
                    min(65535, int(round(st.hopper_total_kg))),
                    min(1000, int(round(1000.0 * st.bin_gravel_kg / st.bin_capacity_kg))),
                    min(1000, int(round(1000.0 * st.bin_sand_kg / st.bin_capacity_kg))),
                    min(65535, int(round(st.mixer_current_a * 10.0))),
                    min(1000, int(round(st.contamination_pct * 10.0))),
                ],
            )
            if batches >= 1 and final_step == PlcStep.IDLE:
                break
            if final_fault != FaultCode.OK and sim_t > 3.5:
                break
    finally:
        client.close()

    latencies_ms.sort()
    p50_ms = latencies_ms[len(latencies_ms) // 2] if latencies_ms else 0.0
    return {
        "case": name,
        "final_step": PlcStep(final_step).name,
        "final_fault": FaultCode(final_fault).name,
        "batches": batches,
        "peak_hopper_kg": round(peak_hopper_kg, 1),
        "max_contam_pct": round(max_contam, 3),
        "mutex_ok": not mutual_exclusion_violated,
        "modbus_p50_ms": round(p50_ms, 2),
        "red_alarm": bool(coils[COIL_LAMP_RED_ALARM]),
    }


def _replay_fn(clip: str):
    rows = list(csv.DictReader((TEMPORAL_DIR / f"pred_states_{clip}.csv").open(encoding="utf-8")))

    def fn(sim_t: float, k: int):
        idx = min(len(rows) - 1, int(sim_t * 10))
        st = STATE_MAP.get(rows[idx]["state_smoothed"].strip().lower(), MaterialState.NONE)
        return st, 0.92, k + 1

    return fn


def main() -> None:
    results = [
        run_case(15021, "TC1_Gravel_Clip_5d81688a", _replay_fn("5d81688a"), max_sim_s=25.0),
        run_case(15022, "TC2_Sand_Clip_0a48349e", _replay_fn("0a48349e"), max_sim_s=25.0),
        run_case(
            15023,
            "TC3_Mixed_FailSafe",
            lambda t, k: (MaterialState.GRAVEL if t < 1.8 else MaterialState.MIXED, 0.80, k + 1),
            max_sim_s=5.0,
        ),
        run_case(
            15024,
            "TC4_Watchdog_Freeze",
            lambda t, k: (MaterialState.GRAVEL, 0.90, k + 1 if t < 1.0 else 20),
            max_sim_s=5.0,
        ),
    ]

    print("\n=== Virtual Commissioning Closed-Loop Verification (Real Modbus TCP) ===")
    for r in results:
        print(
            f"{r['case']:26s} | Step={r['final_step']:14s} | Fault={r['final_fault']:15s} | "
            f"Batches={r['batches']} | PeakKg={r['peak_hopper_kg']:5.1f} | "
            f"Contam={r['max_contam_pct']:4.1f}% | Mutex={r['mutex_ok']} | "
            f"Alarm={str(r['red_alarm']):5s} | Modbus p50={r['modbus_p50_ms']:.2f}ms"
        )

    assert results[0]["batches"] >= 1 and results[0]["max_contam_pct"] == 0.0 and results[0]["mutex_ok"]
    assert results[1]["batches"] >= 1 and results[1]["max_contam_pct"] == 0.0 and results[1]["mutex_ok"]
    assert results[2]["final_fault"] == "MIXED_MATERIAL" and results[2]["red_alarm"]
    assert results[3]["final_fault"] == "VISION_TIMEOUT" and results[3]["red_alarm"]
    print("\nALL 4 VIRTUAL COMMISSIONING TEST CASES PASSED!")


if __name__ == "__main__":
    main()
