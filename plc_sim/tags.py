"""Canonical Modbus TCP I/O Tag Map shared across:
  1. OpenPLC v3 Runtime (`openplc/batching_plc.st`)
  2. Local Soft-PLC fallback (`soft_plc_server.py`)
  3. CoppeliaSim 3D Physics Bridge (`coppelia_plant_sim.py`)
  4. Vision AI Bridge (`vision_plc_bridge.py`)
  5. Vissointan SCADA Edge Bridge (`webservice/edge-bridge/adapters/modbus.py`)

OpenPLC v3 Modbus TCP Address Convention:
  - Coils 0..7              <-> %QX0.0..%QX0.7  (PLC Digital Outputs -> Plant Actuators)
  - Holding Regs 1024..1033 <-> %MW0..%MW9      (External Inputs: Vision AI & Plant Sensors -> PLC)
  - Holding Regs 1034..1043 <-> %MW10..%MW19    (PLC Status/Telemetry Outputs -> HMI / SCADA)
"""
from __future__ import annotations

from enum import IntEnum

MODBUS_HOST = "127.0.0.1"
MODBUS_PORT = 5020  # Use 502 for OpenPLC Docker, 5020 for non-admin local Soft-PLC


class MaterialState(IntEnum):
    NONE = 0
    GRAVEL = 1
    SAND = 2
    MIXED = 3
    AMBIGUOUS = 4


class FaultCode(IntEnum):
    OK = 0
    MIXED_MATERIAL = 1
    AMBIGUOUS_VISION = 2
    VISION_TIMEOUT = 3
    SILO_FULL = 4
    ESTOP_ACTIVE = 5
    INTERLOCK_CONFLICT = 6
    MOTOR_OVERLOAD = 7


class PlcStep(IntEnum):
    IDLE = 0
    DETECTING = 1
    OPENING_GATE = 2
    FEEDING = 3
    DRAINING_BELT = 4
    BATCH_COMPLETE = 5
    FAULT_LOCKED = 9


class ControlMode(IntEnum):
    S0_NAIVE = 0            # No in-flight compensation (cutoff = target)
    S1_FIXED = 1            # Fixed mean in-flight compensation (193 kg)
    S2_VISION_ADAPTIVE = 2  # Vision-selected Beverloo feedforward (160 kg gravel / 226 kg sand)


# ── PLC Digital Outputs (Coils 0..7 <-> %QX0.0..%QX0.7) ─────────────────────
COIL_CMD_GRAVEL_GATE = 0      # %QX0.0  Open Bin 1 (Gravel) Gate
COIL_CMD_SAND_GATE = 1        # %QX0.1  Open Bin 2 (Sand) Gate
COIL_CMD_FEEDER_BELT = 2      # %QX0.2  Run Feeder Belts under Bins
COIL_CMD_COLLECTOR_BELT = 3   # %QX0.3  Run Collector Belt to Weigh Hopper
COIL_CMD_SKIP_HOIST = 4       # %QX0.4  Lift Skip Hoist to Mixer
COIL_CMD_MIXER = 5            # %QX0.5  Run Concrete Mixer
COIL_LAMP_GREEN_RUN = 6       # %QX0.6  Green Run / Ready Lamp
COIL_LAMP_RED_ALARM = 7       # %QX0.7  Red Interlock Alarm Lamp

COIL_NAMES = {
    COIL_CMD_GRAVEL_GATE: "CMD_Gravel_Gate (%QX0.0)",
    COIL_CMD_SAND_GATE: "CMD_Sand_Gate (%QX0.1)",
    COIL_CMD_FEEDER_BELT: "CMD_Feeder_Belt (%QX0.2)",
    COIL_CMD_COLLECTOR_BELT: "CMD_Collector_Belt (%QX0.3)",
    COIL_CMD_SKIP_HOIST: "CMD_Skip_Hoist (%QX0.4)",
    COIL_CMD_MIXER: "CMD_Mixer (%QX0.5)",
    COIL_LAMP_GREEN_RUN: "LAMP_Green_Run (%QX0.6)",
    COIL_LAMP_RED_ALARM: "LAMP_Red_Alarm (%QX0.7)",
}

# ── Holding Registers Base (%MW0 = HR 1024 in OpenPLC v3) ───────────────────
MW_BASE = 1024

# External Inputs -> PLC (%MW0..%MW9)
HR_AI_MATERIAL_STATE = MW_BASE + 0   # %MW0: MaterialState enum (0..4)
HR_AI_CONFIDENCE = MW_BASE + 1       # %MW1: 0..1000 (0.0..100.0%)
HR_AI_HEARTBEAT = MW_BASE + 2        # %MW2: Rolling uint16 counter (watchdog)
HR_PLANT_SENSOR_WORD = MW_BASE + 3   # %MW3: Bitfield of digital plant sensors (see SENSOR_BIT_*)
HR_WEIGH_HOPPER_KG = MW_BASE + 4     # %MW4: Load cell reading (kg, uint16)
HR_BIN1_GRAVEL_PCT = MW_BASE + 5     # %MW5: Bin 1 Gravel level (0..1000 = 0.0..100.0%)
HR_BIN2_SAND_PCT = MW_BASE + 6       # %MW6: Bin 2 Sand level (0..1000 = 0.0..100.0%)
HR_MIXER_CURRENT_X10 = MW_BASE + 7   # %MW7: Mixer motor current * 10 (Amps)
HR_CONTAMINATION_X10 = MW_BASE + 8   # %MW8: Wrong-material contamination * 10 (%)
HR_HMI_CMD_WORD = MW_BASE + 9        # %MW9: Bitfield of HMI commands (see HMI_BIT_*)

# Bit positions inside HR_PLANT_SENSOR_WORD (%MW3)
SENSOR_BIT_TRUCK_PRESENT = 0         # bit 0: PE1 Truck in bay
SENSOR_BIT_LS_GRAVEL_OPEN = 1        # bit 1: Limit Switch Bin 1 Gate fully open
SENSOR_BIT_LS_SAND_OPEN = 2          # bit 2: Limit Switch Bin 2 Gate fully open
SENSOR_BIT_SILO_GRAVEL_FULL = 3      # bit 3: Gravel Silo/Hopper high-level
SENSOR_BIT_SILO_SAND_FULL = 4        # bit 4: Sand Silo/Hopper high-level
SENSOR_BIT_HOPPER_OVERLOAD = 5       # bit 5: Motor/Loadcell overload trip
SENSOR_BIT_ESTOP_OK = 6              # bit 6: 1 = E-Stop healthy (NC), 0 = E-STOP PRESSED

# Bit positions inside HR_HMI_CMD_WORD (%MW9)
HMI_BIT_AUTO_ENABLE = 0              # bit 0: 1 = Auto PLC sequence enabled
HMI_BIT_FAULT_RESET = 1              # bit 1: Rising edge clears latched fault
HMI_BIT_MANUAL_OVERRIDE = 2          # bit 2: Allow operator override (unused in auto)

# PLC Status & Telemetry Outputs -> HMI/SCADA (%MW10..%MW19)
HR_PLC_FAULT_CODE = MW_BASE + 10       # %MW10: FaultCode enum
HR_PLC_STEP = MW_BASE + 11             # %MW11: PlcStep enum
HR_PLC_STABLE_MS = MW_BASE + 12        # %MW12: Vision stability timer elapsed (ms)
HR_PLC_BATCH_COUNT = MW_BASE + 13      # %MW13: Completed batches
HR_PLC_TARGET_KG = MW_BASE + 14        # %MW14: Recipe batch target (kg, default 500)
HR_PLC_INFLIGHT_KG = MW_BASE + 15      # %MW15: Gravel / fixed in-flight cutoff offset (kg)
HR_PLC_ACTIVE_MAT = MW_BASE + 16       # %MW16: Latched active material for current cycle (1=G, 2=S)
HR_PLC_SCAN_COUNTER = MW_BASE + 17     # %MW17: PLC scan heartbeat counter
HR_PLC_INFLIGHT_SAND_KG = MW_BASE + 18 # %MW18: Sand in-flight cutoff offset (kg, Beverloo)
HR_PLC_CONTROL_MODE = MW_BASE + 19     # %MW19: ControlMode (0=Naive, 1=Fixed, 2=VisionAdaptive)


def pack_bits(flags: dict[int, bool]) -> int:
    word = 0
    for bit, val in flags.items():
        if val:
            word |= 1 << bit
    return word


def unpack_bit(word: int, bit: int) -> bool:
    return bool((int(word) >> bit) & 1)
