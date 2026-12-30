"""Local IEC 61131-3 Soft-PLC Modbus TCP Server.

Mirrors `openplc/batching_plc.st` line-for-line with the exact same OpenPLC v3
Modbus TCP address layout:
  - Coils 0..7              <-> %QX0.0..%QX0.7
  - Holding Regs 1024..1033 <-> %MW0..%MW9   (Inputs from Vision & Plant)
  - Holding Regs 1034..1043 <-> %MW10..%MW19 (Telemetry from PLC)

Use this for instant testing without Docker; swap `--port 502` when running
OpenPLC v3 Runtime with `openplc/batching_plc.st` — zero client changes needed.
"""
from __future__ import annotations

import argparse
import threading
import time
from dataclasses import dataclass

from pymodbus.datastore import (
    ModbusSequentialDataBlock,
    ModbusServerContext,
    ModbusSlaveContext,
)
from pymodbus.server import StartTcpServer

from tags import (
    COIL_CMD_COLLECTOR_BELT,
    COIL_CMD_FEEDER_BELT,
    COIL_CMD_GRAVEL_GATE,
    COIL_CMD_MIXER,
    COIL_CMD_SAND_GATE,
    COIL_CMD_SKIP_HOIST,
    COIL_LAMP_GREEN_RUN,
    COIL_LAMP_RED_ALARM,
    ControlMode,
    FaultCode,
    HMI_BIT_AUTO_ENABLE,
    HMI_BIT_FAULT_RESET,
    HR_AI_CONFIDENCE,
    HR_AI_HEARTBEAT,
    HR_AI_MATERIAL_STATE,
    HR_BIN1_GRAVEL_PCT,
    HR_BIN2_SAND_PCT,
    HR_HMI_CMD_WORD,
    HR_PLANT_SENSOR_WORD,
    HR_PLC_ACTIVE_MAT,
    HR_PLC_BATCH_COUNT,
    HR_PLC_CONTROL_MODE,
    HR_PLC_FAULT_CODE,
    HR_PLC_INFLIGHT_KG,
    HR_PLC_INFLIGHT_SAND_KG,
    HR_PLC_SCAN_COUNTER,
    HR_PLC_STABLE_MS,
    HR_PLC_STEP,
    HR_PLC_TARGET_KG,
    HR_WEIGH_HOPPER_KG,
    MODBUS_HOST,
    MODBUS_PORT,
    MaterialState,
    PlcStep,
    SENSOR_BIT_ESTOP_OK,
    SENSOR_BIT_LS_GRAVEL_OPEN,
    SENSOR_BIT_LS_SAND_OPEN,
    SENSOR_BIT_HOPPER_OVERLOAD,
    SENSOR_BIT_SILO_GRAVEL_FULL,
    SENSOR_BIT_SILO_SAND_FULL,
    SENSOR_BIT_TRUCK_PRESENT,
    pack_bits,
    unpack_bit,
)


@dataclass
class TonTimer:
    pt_s: float
    elapsed_s: float = 0.0
    q: bool = False

    def step(self, active: bool, dt: float) -> bool:
        if active:
            self.elapsed_s = min(self.pt_s, self.elapsed_s + dt)
            self.q = self.elapsed_s >= self.pt_s
        else:
            self.elapsed_s = 0.0
            self.q = False
        return self.q


class BatchingPlcLogic:
    """Exact Python twin of `openplc/batching_plc.st` running at 50 ms scan cycle."""

    def __init__(self, target_kg: int = 500, inflight_gravel_kg: int = 160,
                 inflight_sand_kg: int = 226, control_mode: int = ControlMode.S2_VISION_ADAPTIVE,
                 stable_s: float = 1.5, watchdog_s: float = 2.0, drain_s: float = 4.5,
                 batch_hold_s: float = 2.0):
        self.target_kg = target_kg
        self.inflight_gravel_kg = inflight_gravel_kg
        self.inflight_sand_kg = inflight_sand_kg
        self.control_mode = int(control_mode)
        self.ton_stable = TonTimer(stable_s)
        self.ton_watchdog = TonTimer(watchdog_s)
        self.ton_drain = TonTimer(drain_s)
        self.ton_hold = TonTimer(batch_hold_s)

        self.prev_hb = 0
        self.prev_candidate = 0
        self.fault_latched = False
        self.fault_code = int(FaultCode.OK)
        self.step_state = int(PlcStep.IDLE)
        self.active_mat = 0
        self.batch_count = 0
        self.scan_counter = 0

    def scan(self, slave: ModbusSlaveContext, dt: float) -> None:
        self.scan_counter = (self.scan_counter + 1) & 0xFFFF

        # Read %MW0..%MW9 (HR 1024..1033)
        mw_in = slave.getValues(3, HR_AI_MATERIAL_STATE, 10)
        ai_mat = int(mw_in[0])
        ai_hb = int(mw_in[2])
        sensor_word = int(mw_in[3])
        weigh_kg = int(mw_in[4])
        hmi_word = int(mw_in[9])

        # Read configurable recipe & control-mode registers (%MW14..%MW19)
        mw_cfg = slave.getValues(3, HR_PLC_TARGET_KG, 6)
        target_kg = int(mw_cfg[0]) or self.target_kg
        inflight_g = int(mw_cfg[1]) if mw_cfg[1] > 0 else self.inflight_gravel_kg
        inflight_s = int(mw_cfg[4]) if mw_cfg[4] > 0 else self.inflight_sand_kg
        ctrl_mode = int(mw_cfg[5])

        if ctrl_mode == ControlMode.S0_NAIVE:
            active_inflight = 0
        elif ctrl_mode == ControlMode.S1_FIXED:
            active_inflight = (inflight_g + inflight_s) // 2
        else:
            active_inflight = inflight_s if self.active_mat == MaterialState.SAND else inflight_g
        cutoff_kg = max(0, target_kg - active_inflight)

        truck_present = unpack_bit(sensor_word, SENSOR_BIT_TRUCK_PRESENT)
        ls_gravel_open = unpack_bit(sensor_word, SENSOR_BIT_LS_GRAVEL_OPEN)
        ls_sand_open = unpack_bit(sensor_word, SENSOR_BIT_LS_SAND_OPEN)
        silo_gravel_full = unpack_bit(sensor_word, SENSOR_BIT_SILO_GRAVEL_FULL)
        silo_sand_full = unpack_bit(sensor_word, SENSOR_BIT_SILO_SAND_FULL)
        overload = unpack_bit(sensor_word, SENSOR_BIT_HOPPER_OVERLOAD)
        estop_ok = unpack_bit(sensor_word, SENSOR_BIT_ESTOP_OK)

        auto_enable = unpack_bit(hmi_word, HMI_BIT_AUTO_ENABLE)
        fault_reset = unpack_bit(hmi_word, HMI_BIT_FAULT_RESET)

        # Watchdog on Vision heartbeat
        wd_trip = self.ton_watchdog.step(auto_enable and truck_present and (ai_hb == self.prev_hb), dt)
        self.prev_hb = ai_hb

        # Priority safety checks
        if not estop_ok:
            self.fault_latched = True
            self.fault_code = int(FaultCode.ESTOP_ACTIVE)
        elif overload:
            self.fault_latched = True
            self.fault_code = int(FaultCode.MOTOR_OVERLOAD)
        elif wd_trip:
            self.fault_latched = True
            self.fault_code = int(FaultCode.VISION_TIMEOUT)
        elif truck_present and ai_mat == MaterialState.MIXED:
            self.fault_latched = True
            self.fault_code = int(FaultCode.MIXED_MATERIAL)
        elif truck_present and ai_mat == MaterialState.AMBIGUOUS:
            self.fault_latched = True
            self.fault_code = int(FaultCode.AMBIGUOUS_VISION)
        elif (ai_mat == MaterialState.GRAVEL and silo_gravel_full) or (
            ai_mat == MaterialState.SAND and silo_sand_full
        ):
            self.fault_latched = True
            self.fault_code = int(FaultCode.SILO_FULL)

        if self.fault_latched and fault_reset and estop_ok and not overload:
            self.fault_latched = False
            self.fault_code = int(FaultCode.OK)
            self.step_state = int(PlcStep.IDLE)
            self.active_mat = 0

        # Vision stability timer (TON 1500 ms)
        stable_ok = self.ton_stable.step(
            (not self.fault_latched)
            and auto_enable
            and truck_present
            and ai_mat in (MaterialState.GRAVEL, MaterialState.SAND)
            and ai_mat == self.prev_candidate,
            dt,
        )
        self.prev_candidate = ai_mat

        coils = [False] * 8
        if self.fault_latched or not auto_enable:
            coils[COIL_LAMP_RED_ALARM] = self.fault_latched
            self.step_state = int(PlcStep.FAULT_LOCKED if self.fault_latched else PlcStep.IDLE)
            self.ton_drain.step(False, dt)
            self.ton_hold.step(False, dt)
        else:
            coils[COIL_LAMP_GREEN_RUN] = True
            if self.step_state == PlcStep.IDLE:
                self.active_mat = 0
                if truck_present:
                    self.step_state = int(PlcStep.DETECTING)

            elif self.step_state == PlcStep.DETECTING:
                if not truck_present:
                    self.step_state = int(PlcStep.IDLE)
                elif stable_ok:
                    self.active_mat = ai_mat
                    self.step_state = int(PlcStep.OPENING_GATE)

            elif self.step_state == PlcStep.OPENING_GATE:
                coils[COIL_CMD_GRAVEL_GATE] = self.active_mat == MaterialState.GRAVEL
                coils[COIL_CMD_SAND_GATE] = self.active_mat == MaterialState.SAND
                coils[COIL_CMD_COLLECTOR_BELT] = True
                if (self.active_mat == MaterialState.GRAVEL and ls_gravel_open) or (
                    self.active_mat == MaterialState.SAND and ls_sand_open
                ):
                    self.step_state = int(PlcStep.FEEDING)

            elif self.step_state == PlcStep.FEEDING:
                coils[COIL_CMD_GRAVEL_GATE] = self.active_mat == MaterialState.GRAVEL
                coils[COIL_CMD_SAND_GATE] = self.active_mat == MaterialState.SAND
                coils[COIL_CMD_FEEDER_BELT] = True
                coils[COIL_CMD_COLLECTOR_BELT] = True
                if weigh_kg >= cutoff_kg:
                    coils[COIL_CMD_GRAVEL_GATE] = False
                    coils[COIL_CMD_SAND_GATE] = False
                    self.step_state = int(PlcStep.DRAINING_BELT)

            elif self.step_state == PlcStep.DRAINING_BELT:
                coils[COIL_CMD_FEEDER_BELT] = True
                coils[COIL_CMD_COLLECTOR_BELT] = True
                if self.ton_drain.step(True, dt):
                    self.ton_drain.step(False, dt)
                    self.batch_count = (self.batch_count + 1) & 0xFFFF
                    self.step_state = int(PlcStep.BATCH_COMPLETE)

            elif self.step_state == PlcStep.BATCH_COMPLETE:
                coils[COIL_CMD_SKIP_HOIST] = True
                coils[COIL_CMD_MIXER] = True
                if self.ton_hold.step(True, dt):
                    self.ton_hold.step(False, dt)
                    coils[COIL_CMD_SKIP_HOIST] = False
                    coils[COIL_CMD_MIXER] = False
                    self.step_state = int(PlcStep.IDLE)

        # Final hard mutual exclusion guard
        if coils[COIL_CMD_GRAVEL_GATE] and coils[COIL_CMD_SAND_GATE]:
            coils[COIL_CMD_GRAVEL_GATE] = False
            coils[COIL_CMD_SAND_GATE] = False
            self.fault_latched = True
            self.fault_code = int(FaultCode.INTERLOCK_CONFLICT)
            coils[COIL_LAMP_RED_ALARM] = True
            coils[COIL_LAMP_GREEN_RUN] = False

        # Write coils 0..7 and telemetry %MW10..%MW19
        slave.setValues(1, 0, coils)
        slave.setValues(
            3,
            HR_PLC_FAULT_CODE,
            [
                self.fault_code,
                self.step_state,
                int(self.ton_stable.elapsed_s * 1000),
                self.batch_count,
                target_kg,
                inflight_g,
                self.active_mat,
                self.scan_counter,
                inflight_s,
                ctrl_mode,
            ],
        )


def build_datastore(target_kg: int = 500, inflight_gravel_kg: int = 160,
                    inflight_sand_kg: int = 226,
                    control_mode: int = ControlMode.S2_VISION_ADAPTIVE) -> ModbusServerContext:
    coils = ModbusSequentialDataBlock(0, [False] * 64)
    hr = ModbusSequentialDataBlock(0, [0] * 1100)
    slave = ModbusSlaveContext(co=coils, hr=hr)
    # Defaults: E-Stop healthy (bit 6 = 1), Auto enabled (bit 0 = 1), bins at 80%
    slave.setValues(3, HR_PLANT_SENSOR_WORD, [pack_bits({SENSOR_BIT_ESTOP_OK: True})])
    slave.setValues(3, HR_BIN1_GRAVEL_PCT, [800, 800])
    slave.setValues(3, HR_HMI_CMD_WORD, [pack_bits({HMI_BIT_AUTO_ENABLE: True})])
    slave.setValues(
        3,
        HR_PLC_TARGET_KG,
        [target_kg, inflight_gravel_kg, 0, 0, inflight_sand_kg, int(control_mode)],
    )
    return ModbusServerContext(slaves=slave, single=True)


def run_soft_plc(host: str = MODBUS_HOST, port: int = MODBUS_PORT, scan_ms: int = 50,
                 target_kg: int = 500, inflight_gravel_kg: int = 160,
                 inflight_sand_kg: int = 226,
                 control_mode: int = ControlMode.S2_VISION_ADAPTIVE) -> None:
    context = build_datastore(
        target_kg=target_kg,
        inflight_gravel_kg=inflight_gravel_kg,
        inflight_sand_kg=inflight_sand_kg,
        control_mode=control_mode,
    )
    logic = BatchingPlcLogic(
        target_kg=target_kg,
        inflight_gravel_kg=inflight_gravel_kg,
        inflight_sand_kg=inflight_sand_kg,
        control_mode=control_mode,
    )
    stop_evt = threading.Event()

    def _scan_loop() -> None:
        dt = scan_ms / 1000.0
        while not stop_evt.is_set():
            t0 = time.perf_counter()
            logic.scan(context[0], dt)
            sleep_s = dt - (time.perf_counter() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)

    t = threading.Thread(target=_scan_loop, name="plc-scan", daemon=True)
    t.start()
    mode_name = ControlMode(control_mode).name
    print(f"[Soft-PLC] Modbus TCP listening on {host}:{port} (scan={scan_ms} ms, target={target_kg} kg, mode={mode_name})")
    print("[Soft-PLC] Mirroring openplc/batching_plc.st (%QX0.0..0.7, %MW0..%MW19 @ HR 1024..1043)")
    try:
        StartTcpServer(context=context, address=(host, port))
    finally:
        stop_evt.set()


def main() -> None:
    p = argparse.ArgumentParser(description="Local IEC 61131-3 Soft-PLC (Modbus TCP)")
    p.add_argument("--host", default=MODBUS_HOST)
    p.add_argument("--port", type=int, default=MODBUS_PORT)
    p.add_argument("--scan-ms", type=int, default=50)
    p.add_argument("--target-kg", type=int, default=500)
    p.add_argument("--inflight-gravel-kg", type=int, default=160)
    p.add_argument("--inflight-sand-kg", type=int, default=226)
    p.add_argument("--control-mode", type=int, choices=(0, 1, 2), default=2,
                   help="0=S0_NAIVE, 1=S1_FIXED, 2=S2_VISION_ADAPTIVE")
    args = p.parse_args()
    run_soft_plc(
        args.host,
        args.port,
        args.scan_ms,
        args.target_kg,
        args.inflight_gravel_kg,
        args.inflight_sand_kg,
        args.control_mode,
    )


if __name__ == "__main__":
    main()
