"""First-Principles Concrete Batching Plant Process Physics.

Models real industrial aggregate batching dynamics (driven solely by PLC actuator
outputs; no scripted cycle timer):
  1. Linear pneumatic gate dynamics (stroke time 1.2 s) + physical Limit Switches
  2. Beverloo Granular Flow Law for Gravel vs Sand bin discharge:
         dm/dt = C * rho_b * sqrt(g) * opening * (D - k * d_p)^(5/2)
  3. FIFO Discrete Belt Transport Delay (conveyor belt length L, speed v) producing
     realistic In-Flight Mass Overshoot when closing gates late
  4. Weigh Hopper Load Cell + Wrong-Material Contamination Tracker (kg & %)
  5. Mixer & Skip Hoist Motor Current / Thermal Load Dynamics
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from tags import (
    COIL_CMD_COLLECTOR_BELT,
    COIL_CMD_FEEDER_BELT,
    COIL_CMD_GRAVEL_GATE,
    COIL_CMD_MIXER,
    COIL_CMD_SAND_GATE,
    COIL_CMD_SKIP_HOIST,
    MaterialState,
)

G_ACCEL = 9.81


@dataclass
class GranularMaterial:
    name: str
    bulk_density_kg_m3: float   # rho_b
    particle_dia_m: float       # d_p
    beverloo_c: float = 0.58    # empirical discharge constant C
    beverloo_k: float = 1.4     # shape factor k

    def max_flow_kg_s(self, orifice_dia_m: float = 0.36) -> float:
        eff_d = max(0.0, orifice_dia_m - self.beverloo_k * self.particle_dia_m)
        return self.beverloo_c * self.bulk_density_kg_m3 * math.sqrt(G_ACCEL) * (eff_d ** 2.5)


GRAVEL_PROPS = GranularMaterial("gravel", bulk_density_kg_m3=1550.0, particle_dia_m=0.020)
SAND_PROPS = GranularMaterial("sand", bulk_density_kg_m3=1600.0, particle_dia_m=0.0015)


@dataclass
class PlantPhysicsState:
    # Physical gate positions (0.0 = closed, 1.0 = fully open)
    gate_gravel_pos: float = 0.0
    gate_sand_pos: float = 0.0

    # Belt velocities (m/s)
    feeder_speed_mps: float = 0.0
    collector_speed_mps: float = 0.0

    # Bin inventories (kg)
    bin_gravel_kg: float = 8000.0
    bin_sand_kg: float = 8000.0
    bin_capacity_kg: float = 10000.0

    # Weigh hopper accumulated masses (kg)
    hopper_gravel_kg: float = 0.0
    hopper_sand_kg: float = 0.0

    # Skip hoist elevation (0..1) and mixer current (A)
    skip_pos: float = 0.0
    mixer_current_a: float = 0.0
    motor_temp_c: float = 38.0

    # Contamination tracking for current batch
    intended_material: int = 0
    contamination_kg: float = 0.0

    # External scenario controls
    truck_present: bool = True
    estop_ok: bool = True
    force_overload: bool = False

    # FIFO belt segments: each cell holds (gravel_kg, sand_kg)
    belt_cells: deque = field(default_factory=lambda: deque([(0.0, 0.0)] * 24, maxlen=24))
    _belt_progress_cells: float = 0.0

    @property
    def hopper_total_kg(self) -> float:
        return self.hopper_gravel_kg + self.hopper_sand_kg

    @property
    def belt_inflight_kg(self) -> float:
        return sum(g + s for g, s in self.belt_cells)

    @property
    def contamination_pct(self) -> float:
        tot = self.hopper_total_kg
        if tot <= 1e-6:
            return 0.0
        return 100.0 * self.contamination_kg / tot

    @property
    def ls_gravel_open(self) -> bool:
        return self.gate_gravel_pos >= 0.98

    @property
    def ls_sand_open(self) -> bool:
        return self.gate_sand_pos >= 0.98

    @property
    def silo_gravel_full(self) -> bool:
        return self.bin_gravel_kg >= 0.98 * self.bin_capacity_kg

    @property
    def silo_sand_full(self) -> bool:
        return self.bin_sand_kg >= 0.98 * self.bin_capacity_kg


class BatchingPlantPhysics:
    """First-principles physics integrator stepped at dt (e.g. 0.05 s)."""

    def __init__(self, belt_length_m: float = 4.8, belt_nominal_mps: float = 1.6,
                 gate_stroke_s: float = 1.0, orifice_dia_m: float = 0.22):
        self.belt_length_m = belt_length_m
        self.belt_nominal_mps = belt_nominal_mps
        self.gate_stroke_s = gate_stroke_s
        self.orifice_dia_m = orifice_dia_m
        self.state = PlantPhysicsState()
        self.n_cells = len(self.state.belt_cells)
        self.cell_len_m = belt_length_m / self.n_cells
        self.q_gravel_max = GRAVEL_PROPS.max_flow_kg_s(orifice_dia_m)
        self.q_sand_max = SAND_PROPS.max_flow_kg_s(orifice_dia_m)

    def reset_hopper(self) -> None:
        self.state.hopper_gravel_kg = 0.0
        self.state.hopper_sand_kg = 0.0
        self.state.contamination_kg = 0.0
        self.state.intended_material = 0

    def step(self, coils: list[bool], dt: float, expected_material: int = 0) -> dict:
        st = self.state
        cmd_g = bool(coils[COIL_CMD_GRAVEL_GATE])
        cmd_s = bool(coils[COIL_CMD_SAND_GATE])
        cmd_feed = bool(coils[COIL_CMD_FEEDER_BELT])
        cmd_coll = bool(coils[COIL_CMD_COLLECTOR_BELT])
        cmd_skip = bool(coils[COIL_CMD_SKIP_HOIST])
        cmd_mix = bool(coils[COIL_CMD_MIXER])

        if expected_material in (MaterialState.GRAVEL, MaterialState.SAND) and st.intended_material == 0:
            st.intended_material = expected_material

        # 1. Pneumatic gate travel dynamics
        rate = dt / self.gate_stroke_s
        st.gate_gravel_pos = min(1.0, st.gate_gravel_pos + rate) if cmd_g else max(0.0, st.gate_gravel_pos - rate)
        st.gate_sand_pos = min(1.0, st.gate_sand_pos + rate) if cmd_s else max(0.0, st.gate_sand_pos - rate)

        # 2. First-order conveyor inertia (tau = 0.4 s)
        alpha = min(1.0, dt / 0.4)
        st.feeder_speed_mps += ((self.belt_nominal_mps if cmd_feed else 0.0) - st.feeder_speed_mps) * alpha
        st.collector_speed_mps += ((self.belt_nominal_mps if cmd_coll else 0.0) - st.collector_speed_mps) * alpha

        # 3. Beverloo granular discharge from bins onto belt tail
        dm_g = min(st.bin_gravel_kg, self.q_gravel_max * st.gate_gravel_pos * dt)
        dm_s = min(st.bin_sand_kg, self.q_sand_max * st.gate_sand_pos * dt)
        st.bin_gravel_kg -= dm_g
        st.bin_sand_kg -= dm_s

        # Add freshly discharged mass into belt tail cell [0]
        tail_g, tail_s = st.belt_cells[0]
        st.belt_cells[0] = (tail_g + dm_g, tail_s + dm_s)

        # 4. Belt transport delay (FIFO shift proportional to collector speed)
        delivered_g = 0.0
        delivered_s = 0.0
        eff_speed = max(st.collector_speed_mps, 0.5 * st.feeder_speed_mps)
        st._belt_progress_cells += (eff_speed * dt) / self.cell_len_m
        while st._belt_progress_cells >= 1.0:
            st._belt_progress_cells -= 1.0
            out_g, out_s = st.belt_cells.pop()
            delivered_g += out_g
            delivered_s += out_s
            st.belt_cells.appendleft((0.0, 0.0))

        st.hopper_gravel_kg += delivered_g
        st.hopper_sand_kg += delivered_s

        # Track wrong-material contamination if active material mismatches discharged material
        if st.intended_material == MaterialState.GRAVEL:
            st.contamination_kg += delivered_s
        elif st.intended_material == MaterialState.SAND:
            st.contamination_kg += delivered_g

        # 5. Skip hoist & mixer dynamics (hoist empties hopper at top)
        if cmd_skip:
            st.skip_pos = min(1.0, st.skip_pos + dt / 1.5)
            if st.skip_pos >= 0.95 and st.hopper_total_kg > 0.0:
                self.reset_hopper()
        else:
            st.skip_pos = max(0.0, st.skip_pos - dt / 1.5)

        if cmd_mix:
            load_factor = min(1.5, st.hopper_total_kg / 500.0)
            target_a = 18.0 + 26.0 * load_factor
            st.mixer_current_a += (target_a - st.mixer_current_a) * min(1.0, dt / 0.5)
            st.motor_temp_c = min(95.0, st.motor_temp_c + 0.35 * dt)
        else:
            st.mixer_current_a *= max(0.0, 1.0 - dt / 0.3)
            st.motor_temp_c = max(35.0, st.motor_temp_c - 0.15 * dt)

        overload = st.force_overload or (st.hopper_total_kg > 1200.0) or (st.motor_temp_c > 88.0)

        return {
            "dm_gravel_kg": dm_g,
            "dm_sand_kg": dm_s,
            "delivered_gravel_kg": delivered_g,
            "delivered_sand_kg": delivered_s,
            "hopper_total_kg": st.hopper_total_kg,
            "belt_inflight_kg": st.belt_inflight_kg,
            "contamination_pct": st.contamination_pct,
            "overload": overload,
        }
