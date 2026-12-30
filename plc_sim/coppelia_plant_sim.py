"""CoppeliaSim Edu 3D Physics Plant + Modbus TCP Closed-Loop Bridge.

Modes:
  --mode coppelia  Connects to CoppeliaSim Edu (ZeroMQ Remote API on port 23000),
                   builds a physics-enabled concrete batching plant scene using
                   real dimensions extracted from `centrale-beton.glb`, spawns
                   falling rigid-body gravel/sand particles on motorized conveyors,
                   and syncs Sensors <-> Coils with OpenPLC / Soft-PLC via Modbus TCP.
  --mode headless  Runs the exact same first-principles Beverloo + FIFO Conveyor
                   Process Physics over Modbus TCP without CoppeliaSim open (great
                   for automated verification and thesis experiment CSV logging).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
from pymodbus.client import ModbusTcpClient

from process_physics import BatchingPlantPhysics
from tags import (
    COIL_CMD_COLLECTOR_BELT,
    COIL_CMD_FEEDER_BELT,
    COIL_CMD_GRAVEL_GATE,
    COIL_CMD_MIXER,
    COIL_CMD_SAND_GATE,
    COIL_CMD_SKIP_HOIST,
    COIL_LAMP_GREEN_RUN,
    COIL_LAMP_RED_ALARM,
    FaultCode,
    HR_AI_MATERIAL_STATE,
    HR_BIN1_GRAVEL_PCT,
    HR_BIN2_SAND_PCT,
    HR_CONTAMINATION_X10,
    HR_MIXER_CURRENT_X10,
    HR_PLANT_SENSOR_WORD,
    HR_PLC_ACTIVE_MAT,
    HR_PLC_BATCH_COUNT,
    HR_PLC_FAULT_CODE,
    HR_PLC_STEP,
    HR_WEIGH_HOPPER_KG,
    MODBUS_HOST,
    MODBUS_PORT,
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

LAYOUT_JSON = Path(__file__).resolve().parent / "assets" / "plant_layout.json"


CAD_CAL_JSON = Path(__file__).resolve().parent / "assets" / "cad" / "cad_calibration.json"
SCENE_OUT = Path(__file__).resolve().parent / "assets" / "batching_plant_real_cad.ttt"


def _load_obj_arrays(obj_path: Path) -> tuple[list[float], list[int]]:
    verts: list[float] = []
    idx: list[int] = []
    with obj_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("v "):
                parts = ln.split()
                verts.extend((float(parts[1]), float(parts[2]), float(parts[3])))
            elif ln.startswith("f "):
                parts = ln.split()
                idx.extend((int(parts[1]) - 1, int(parts[2]) - 1, int(parts[3]) - 1))
    return verts, idx


class CoppeliaSceneController:
    """Loads the REAL `centrale-beton.glb` concrete batching plant CAD into
    CoppeliaSim Edu V4.11 and aligns invisible physics conveyors, sliding gates,
    sensors, movable CAD skip hoist, and rigid-body gravel/sand particles directly
    inside the real factory geometry.
    """

    def __init__(self, zmq_port: int = 23000, load_obj: bool = True):
        try:
            from coppeliasim_zmqremoteapi_client import RemoteAPIClient
        except ImportError as exc:
            raise RuntimeError(
                "Missing `coppeliasim-zmqremoteapi-client`. Install with:\n"
                "  uv pip install coppeliasim-zmqremoteapi-client"
            ) from exc

        self.client = RemoteAPIClient(port=zmq_port)
        self.sim = self.client.require("sim")
        self.handles: dict[str, int] = {}
        self.particles: list[tuple[int, int]] = []  # (shape_handle, MaterialState)
        self.max_particles = 36
        self.spawn_tick = 0
        self.load_obj = load_obj
        self.cal: dict = {}
        self.skip_base_pos: list[float] = [0.0, 0.0, 0.0]
        self._build_scene()

    def _shape(self, kind: int, name: str, size: list[float], pos: list[float], color: list[float],
               rot: list[float] | None = None, dynamic: bool = False, respondable: bool = True,
               visible: bool = True, mass: float = 1.0) -> int:
        opts = 8 if dynamic else 0
        h = self.sim.createPrimitiveShape(kind, size, opts)
        self.sim.setObjectAlias(h, name)
        self.sim.setObjectPosition(h, -1, pos)
        if rot is not None:
            self.sim.setObjectOrientation(h, -1, rot)
        self.sim.setShapeColor(h, None, self.sim.colorcomponent_ambient_diffuse, color)
        self.sim.setObjectInt32Param(h, self.sim.shapeintparam_static, 0 if dynamic else 1)
        self.sim.setObjectInt32Param(h, self.sim.shapeintparam_respondable, 1 if respondable else 0)
        if not visible:
            # Hide physics-only collision walls on layer 9 so only real CAD shows
            self.sim.setObjectInt32Param(h, self.sim.objintparam_visibility_layer, 256)
        if dynamic:
            self.sim.setShapeMass(h, mass)
        return h

    def _box(self, name: str, size: list[float], pos: list[float], color: list[float],
             rot: list[float] | None = None, dynamic: bool = False, respondable: bool = True,
             visible: bool = True, mass: float = 1.0) -> int:
        return self._shape(
            self.sim.primitiveshape_cuboid, name, size, pos, color, rot, dynamic, respondable, visible, mass
        )

    def _cyl(self, name: str, size: list[float], pos: list[float], color: list[float],
             rot: list[float] | None = None, respondable: bool = False) -> int:
        return self._shape(
            self.sim.primitiveshape_cylinder, name, size, pos, color, rot, False, respondable, True, 1.0
        )

    def _build_scene(self) -> None:
        sim = self.sim
        if sim.getSimulationState() != sim.simulation_stopped:
            sim.stopSimulation()
            for _ in range(30):
                if sim.getSimulationState() == sim.simulation_stopped:
                    break
                time.sleep(0.1)
        sim.closeScene()

        if not CAD_CAL_JSON.exists():
            raise FileNotFoundError(
                f"Real CAD export missing: {CAD_CAL_JSON}\n"
                "Run: bun plc_sim/convert_cad_for_coppelia.mjs"
            )
        self.cal = json.loads(CAD_CAL_JSON.read_text(encoding="utf-8"))
        parts = self.cal["parts"]

        # ── 1. Import REAL Concrete Batching Plant CAD (`centrale-beton.glb`) ──
        cad_root = sim.createDummy(0.05)
        sim.setObjectAlias(cad_root, "Centrale_a_Beton_CAD")
        print(f"[CoppeliaSim] Importing {len(self.cal['static_cad_files'])} real factory CAD color groups...", flush=True)
        for i, entry in enumerate(self.cal["static_cad_files"], 1):
            obj_p = Path(entry["file"])
            if not obj_p.exists():
                continue
            verts, idx = _load_obj_arrays(obj_p)
            if len(idx) < 3:
                continue
            h = sim.createShape(0, 0.35, verts, idx)
            sim.setObjectAlias(h, entry["name"].replace(".obj", ""))
            sim.setShapeColor(h, None, sim.colorcomponent_ambient_diffuse, entry["rgb"])
            sim.setObjectInt32Param(h, sim.shapeintparam_static, 1)
            sim.setObjectInt32Param(h, sim.shapeintparam_respondable, 0)
            sim.setObjectParent(h, cad_root, True)
        print("[CoppeliaSim] Finished importing real factory CAD!", flush=True)

        # Import movable REAL CAD Skip Hoist
        skip_entries = self.cal.get("skip_cad_files", [])
        if skip_entries and Path(skip_entries[0]["file"]).exists():
            verts, idx = _load_obj_arrays(Path(skip_entries[0]["file"]))
            h_skip = sim.createShape(0, 0.35, verts, idx)
            sim.setObjectAlias(h_skip, "CAD_Skip_Hoist")
            sim.setShapeColor(h_skip, None, sim.colorcomponent_ambient_diffuse, [0.95, 0.72, 0.12])
            sim.setObjectInt32Param(h_skip, sim.shapeintparam_static, 1)
            sim.setObjectInt32Param(h_skip, sim.shapeintparam_respondable, 0)
            self.handles["skip_bucket"] = h_skip
            self.skip_base_pos = list(sim.getObjectPosition(h_skip, -1))
        else:
            self.handles["skip_bucket"] = self._box("CAD_Skip_Hoist", [1.0, 0.8, 0.6], [-2.29, 0.06, 0.3], [0.95, 0.72, 0.12], respondable=False)
            self.skip_base_pos = [-2.29, 0.06, 0.3]

        # ── 2. Align Real Physics Colliders & Actuators Inside the Real CAD ──
        b1 = parts["aggregate_bin_1"]["center"]     # (-9.06, +5.86, 2.66)
        b2 = parts["aggregate_bin_2"]["center"]     # (-9.06, +2.74, 2.66)
        belt1 = parts["belt_conveyor_1"]            # (-9.00, +3.68, 1.48), size (0.71, 6.84, 0.50)
        cbelt = parts["aggregate_belt"]             # (-6.49, -0.04, 1.23), size (6.80, 0.71, 1.27)
        skip_c = parts["skip_hoist"]["center"]      # (-2.29, +0.06, 0.25)

        self.b1_spout = [b1[0], b1[1], 1.92]
        self.b2_spout = [b2[0], b2[1], 1.92]

        # Visible industrial sliding pneumatic gates mounted directly beneath Bin 1 & Bin 2 spouts
        self.handles["gate_gravel"] = self._box(
            "Gate_Bin1_Gravel", [1.15, 1.15, 0.10], [b1[0], b1[1], 1.82], [0.88, 0.20, 0.18], respondable=True
        )
        self.handles["gate_sand"] = self._box(
            "Gate_Bin2_Sand", [1.15, 1.15, 0.10], [b2[0], b2[1], 1.82], [0.92, 0.52, 0.12], respondable=True
        )

        # Invisible physics collider track aligned to real CAD `belt_conveyor_1` (-Y flow)
        b1_x = belt1["center"][0]
        b1_y = belt1["center"][1]
        b1_z = belt1["center"][2] - 0.05
        b1_len = belt1["size"][1] + 0.6
        self._box("Phys_FeederBelt_Floor", [1.05, b1_len, 0.10], [b1_x, b1_y, b1_z], [0.2, 0.2, 0.2], visible=False)
        self._box("Phys_FeederBelt_RailL", [0.08, b1_len, 0.45], [b1_x - 0.52, b1_y, b1_z + 0.25], [0.2, 0.2, 0.2], visible=False)
        self._box("Phys_FeederBelt_RailR", [0.08, b1_len, 0.45], [b1_x + 0.52, b1_y, b1_z + 0.25], [0.2, 0.2, 0.2], visible=False)
        self._box("Phys_FeederBelt_Stop", [1.10, 0.10, 0.55], [b1_x, -0.58, b1_z + 0.25], [0.2, 0.2, 0.2], visible=False)

        # Invisible physics collider track aligned to real CAD `aggregate_belt` (+X flow to Skip Hoist)
        cx, cy, cz = cbelt["center"][0], cbelt["center"][1], cbelt["center"][2] - 0.25
        clen = cbelt["size"][0] + 0.4
        self._box("Phys_CollectorBelt_Floor", [clen, 1.00, 0.10], [cx, cy, cz], [0.2, 0.2, 0.2], visible=False)
        self._box("Phys_CollectorBelt_RailN", [clen, 0.08, 0.42], [cx, cy + 0.48, cz + 0.22], [0.2, 0.2, 0.2], visible=False)
        self._box("Phys_CollectorBelt_RailS", [clen, 0.08, 0.42], [cx, cy - 0.48, cz + 0.22], [0.2, 0.2, 0.2], visible=False)

        # Invisible catch basin inside the real CAD Skip Hoist Weigh Hopper
        self._box("Phys_SkipHopper_Floor", [1.5, 1.3, 0.12], [skip_c[0], skip_c[1], 0.12], [0.2, 0.2, 0.2], visible=False)
        self._box("Phys_SkipHopper_E", [0.10, 1.3, 0.85], [skip_c[0] + 0.72, skip_c[1], 0.55], [0.2, 0.2, 0.2], visible=False)
        self._box("Phys_SkipHopper_N", [1.5, 0.10, 0.85], [skip_c[0], skip_c[1] + 0.62, 0.55], [0.2, 0.2, 0.2], visible=False)
        self._box("Phys_SkipHopper_S", [1.5, 0.10, 0.85], [skip_c[0], skip_c[1] - 0.62, 0.55], [0.2, 0.2, 0.2], visible=False)

        # Visible Status Indicators mounted neatly on the plant: PE1 Laser + Industrial Stack Tower
        self.handles["pe_beam"] = self._box(
            "PE1_Sensor_Beam", [0.05, 0.90, 0.05], [-7.5, cy, cz + 0.26], [0.1, 0.95, 0.2], respondable=False
        )
        self._cyl("Stack_Pole", [0.14, 0.14, 4.8], [-11.5, 4.2, 2.4], [0.25, 0.28, 0.32])
        self.handles["lamp_green"] = self._cyl("Lamp_Green_Run", [0.46, 0.46, 0.46], [-11.5, 4.2, 5.05], [0.1, 0.3, 0.1])
        self.handles["lamp_red"] = self._cyl("Lamp_Red_Alarm", [0.46, 0.46, 0.46], [-11.5, 4.2, 5.62], [0.3, 0.1, 0.1])

        # ── 3. Frame Camera Directly on the Real 24m Concrete Batching Plant ──
        try:
            cam = sim.getObject("/DefaultCamera")
            eye = np.array([-17.5, -13.0, 12.5], dtype=np.float64)
            target = np.array([-1.5, 0.8, 3.0], dtype=np.float64)
            z_ax = target - eye
            z_ax /= np.linalg.norm(z_ax)
            x_ax = np.cross(np.array([0.0, 0.0, 1.0]), z_ax)
            x_ax /= np.linalg.norm(x_ax)
            y_ax = np.cross(z_ax, x_ax)
            mat = [
                float(x_ax[0]), float(y_ax[0]), float(z_ax[0]), float(eye[0]),
                float(x_ax[1]), float(y_ax[1]), float(z_ax[1]), float(eye[1]),
                float(x_ax[2]), float(y_ax[2]), float(z_ax[2]), float(eye[2]),
            ]
            sim.setObjectMatrix(cam, -1, mat)
        except Exception:
            pass

        # ── 4. Native 60Hz Lua Conveyor Physics Script aligned to CAD belts ──
        lua_conveyor = f"""
function sysCall_init()
    sim = require('sim')
end
function sysCall_actuation()
    local vf = sim.getFloatProperty(sim.handle_scene, 'signal.belt_feeder_v', {{noError=true}}) or 0.0
    local vc = sim.getFloatProperty(sim.handle_scene, 'signal.belt_collector_v', {{noError=true}}) or 0.0
    local objs = sim.getObjectsInTree(sim.handle_scene, sim.sceneobject_shape)
    local pe_blocked = false
    for i = 1, #objs do
        local h = objs[i]
        local alias = sim.getObjectAlias(h)
        if alias == 'Gravel_Particle' or alias == 'Sand_Particle' then
            local p = sim.getObjectPosition(h, -1)
            local px, py, pz = p[1], p[2], p[3]
            if math.abs(px - (-7.5)) < 0.45 and math.abs(py - ({cy:.2f})) < 0.55 then
                pe_blocked = true
            end
            -- On Feeder Belt 1 (x ~ -9.0, y in [0.1..7.2]): drive in -Y toward collector transfer
            if math.abs(px - ({b1_x:.2f})) < 0.65 and py > 0.15 and py < 7.2 and pz > 1.25 and pz < 2.05 and vf > 0.05 then
                local fx = ({b1_x:.2f} - px) * 18.0
                sim.addForceAndTorque(h, {{fx, -32.0 * (vf / 1.6), 0.0}}, {{0.0, 0.0, 0.0}})
            -- On Collector Aggregate Belt (y ~ 0, x in [-9.6..-2.8]): drive in +X into Skip Hoist
            elseif math.abs(py - ({cy:.2f})) < 0.65 and px > -9.6 and px < -2.75 and pz > 0.80 and pz < 1.65 and vc > 0.05 then
                local fy = ({cy:.2f} - py) * 18.0
                sim.addForceAndTorque(h, {{38.0 * (vc / 1.6), fy, 0.0}}, {{0.0, 0.0, 0.0}})
            end
        end
    end
    local pe = sim.getObject('/PE1_Sensor_Beam', {{noError=true}})
    if pe ~= -1 then
        local col = pe_blocked and {{1.0, 0.55, 0.05}} or {{0.1, 0.95, 0.2}}
        sim.setShapeColor(pe, nil, sim.colorcomponent_ambient_diffuse, col)
    end
end
"""
        try:
            scr = sim.createScript(sim.scripttype_simulation, lua_conveyor)
            sim.setObjectParent(scr, cad_root, True)
            self._use_lua_conveyor = True
        except Exception:
            self._use_lua_conveyor = False

        try:
            SCENE_OUT.parent.mkdir(parents=True, exist_ok=True)
            sim.saveScene(str(SCENE_OUT))
        except Exception:
            pass

        sim.startSimulation()
        print(f"[CoppeliaSim] REAL Centrale a Beton Factory CAD loaded & running! (saved: {SCENE_OUT})")

    def _spawn_particle(self, mat: int) -> None:
        sim = self.sim
        if len(self.particles) >= self.max_particles:
            old_h, _ = self.particles.pop(0)
            try:
                sim.removeObjects([old_h])
            except Exception:
                pass
        if mat == MaterialState.GRAVEL:
            bx, by, bz = self.b1_spout
            h = self._box(
                "Gravel_Particle",
                [0.20, 0.18, 0.14],
                [bx + random.uniform(-0.22, 0.22), by + random.uniform(-0.22, 0.22), bz - 0.18],
                [0.38, 0.41, 0.45],
                dynamic=True,
                respondable=True,
                mass=2.2,
            )
        else:
            bx, by, bz = self.b2_spout
            h = self._shape(
                sim.primitiveshape_spheroid,
                "Sand_Particle",
                [0.16, 0.16, 0.16],
                [bx + random.uniform(-0.22, 0.22), by + random.uniform(-0.22, 0.22), bz - 0.18],
                [0.92, 0.74, 0.28],
                dynamic=True,
                respondable=True,
                mass=1.6,
            )
        self.particles.append((h, mat))

    def sync_visuals(self, physics: BatchingPlantPhysics, coils: list[bool]) -> None:
        sim = self.sim
        st = physics.state

        # Slide real pneumatic gates beneath Bin 1 & Bin 2 spouts + color green when open
        b1x, b1y, _ = self.b1_spout
        b2x, b2y, _ = self.b2_spout
        sim.setObjectPosition(self.handles["gate_gravel"], -1, [b1x - 1.15 * st.gate_gravel_pos, b1y, 1.82])
        sim.setObjectPosition(self.handles["gate_sand"], -1, [b2x - 1.15 * st.gate_sand_pos, b2y, 1.82])
        sim.setShapeColor(
            self.handles["gate_gravel"], None, sim.colorcomponent_ambient_diffuse,
            [0.15, 0.85, 0.25] if st.gate_gravel_pos > 0.5 else [0.88, 0.20, 0.18],
        )
        sim.setShapeColor(
            self.handles["gate_sand"], None, sim.colorcomponent_ambient_diffuse,
            [0.15, 0.85, 0.25] if st.gate_sand_pos > 0.5 else [0.92, 0.52, 0.12],
        )

        # Climb the REAL CAD Skip Hoist diagonally from (-2.29, 0.06, 0.25) toward Mixer (+1.42, 0.02, 5.17)
        sx, sy, sz = self.skip_base_pos
        sim.setObjectPosition(
            self.handles["skip_bucket"], -1,
            [sx + 2.85 * st.skip_pos, sy, sz + 4.45 * st.skip_pos],
        )

        # Update stack tower lamps
        g_col = [0.10, 0.95, 0.22] if coils[COIL_LAMP_GREEN_RUN] else [0.10, 0.22, 0.10]
        r_col = [1.00, 0.12, 0.12] if coils[COIL_LAMP_RED_ALARM] else [0.25, 0.10, 0.10]
        sim.setShapeColor(self.handles["lamp_green"], None, sim.colorcomponent_ambient_diffuse, g_col)
        sim.setShapeColor(self.handles["lamp_red"], None, sim.colorcomponent_ambient_diffuse, r_col)

        # Spawn falling physical gravel/sand particles directly under CAD Bin 1 & Bin 2
        self.spawn_tick += 1
        if self.spawn_tick % 3 == 0:
            if st.gate_gravel_pos > 0.35:
                self._spawn_particle(MaterialState.GRAVEL)
            if st.gate_sand_pos > 0.35:
                self._spawn_particle(MaterialState.SAND)

        if getattr(self, "_use_lua_conveyor", False):
            sim.setFloatProperty(sim.handle_scene, "signal.belt_feeder_v", float(st.feeder_speed_mps))
            sim.setFloatProperty(sim.handle_scene, "signal.belt_collector_v", float(st.collector_speed_mps))


def run_plant_bridge(mode: str, host: str, port: int, zmq_port: int, dt: float,
                     duration_s: float | None, log_csv: Path | None, load_obj: bool) -> None:
    client = ModbusTcpClient(host=host, port=port, timeout=2.0)
    if not client.connect():
        raise ConnectionError(f"Cannot connect to PLC Modbus TCP at {host}:{port}")

    physics = BatchingPlantPhysics()
    coppelia = CoppeliaSceneController(zmq_port=zmq_port, load_obj=load_obj) if mode == "coppelia" else None

    csv_file = None
    csv_writer = None
    if log_csv:
        log_csv.parent.mkdir(parents=True, exist_ok=True)
        csv_file = log_csv.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "t_s", "plc_step", "fault_code", "ai_state", "cmd_gravel_gate", "cmd_sand_gate",
            "cmd_feeder", "cmd_collector", "gate_g_pos", "gate_s_pos",
            "hopper_kg", "inflight_kg", "contamination_pct", "mixer_a", "batch_count",
        ])

    t_start = time.perf_counter()
    prev_t = t_start
    last_print = 0.0
    print(f"[PlantSim:{mode}] Connected to PLC {host}:{port} | Beverloo max flow: "
          f"gravel={physics.q_gravel_max:.1f} kg/s, sand={physics.q_sand_max:.1f} kg/s")

    try:
        while True:
            loop_t0 = time.perf_counter()
            dt_real = max(0.01, min(0.25, loop_t0 - prev_t))
            prev_t = loop_t0
            elapsed = loop_t0 - t_start
            if duration_s is not None and elapsed >= duration_s:
                break

            # 1. Read PLC output coils (0..7) and telemetry (%MW10..%MW16)
            rc = client.read_coils(address=0, count=8)
            rr_ai = client.read_holding_registers(address=HR_AI_MATERIAL_STATE, count=3)
            rr_tel = client.read_holding_registers(address=HR_PLC_FAULT_CODE, count=7)
            if rc.isError() or rr_ai.isError() or rr_tel.isError():
                time.sleep(dt)
                continue

            coils = list(rc.bits[:8])
            ai_state = int(rr_ai.registers[0])
            fault_code = int(rr_tel.registers[0])
            plc_step = int(rr_tel.registers[1])
            batch_count = int(rr_tel.registers[3])
            active_mat = int(rr_tel.registers[6])

            # 2. Step First-Principles Process Physics using real elapsed dt
            diag = physics.step(coils, dt_real, expected_material=active_mat or ai_state)

            # 3. Sync 3D CoppeliaSim scene if enabled
            if coppelia is not None:
                coppelia.sync_visuals(physics, coils)

            # 4. Write physical sensors back into PLC %MW3..%MW8 (HR 1027..1032)
            st = physics.state
            sensor_word = pack_bits({
                SENSOR_BIT_TRUCK_PRESENT: st.truck_present,
                SENSOR_BIT_LS_GRAVEL_OPEN: st.ls_gravel_open,
                SENSOR_BIT_LS_SAND_OPEN: st.ls_sand_open,
                SENSOR_BIT_SILO_GRAVEL_FULL: st.silo_gravel_full,
                SENSOR_BIT_SILO_SAND_FULL: st.silo_sand_full,
                SENSOR_BIT_HOPPER_OVERLOAD: diag["overload"],
                SENSOR_BIT_ESTOP_OK: st.estop_ok,
            })
            regs = [
                sensor_word,
                min(65535, int(round(st.hopper_total_kg))),
                min(1000, int(round(1000.0 * st.bin_gravel_kg / st.bin_capacity_kg))),
                min(1000, int(round(1000.0 * st.bin_sand_kg / st.bin_capacity_kg))),
                min(65535, int(round(st.mixer_current_a * 10.0))),
                min(1000, int(round(st.contamination_pct * 10.0))),
            ]
            client.write_registers(address=HR_PLANT_SENSOR_WORD, values=regs)

            if csv_writer:
                csv_writer.writerow([
                    round(elapsed, 3), plc_step, fault_code, ai_state,
                    int(coils[COIL_CMD_GRAVEL_GATE]), int(coils[COIL_CMD_SAND_GATE]),
                    int(coils[COIL_CMD_FEEDER_BELT]), int(coils[COIL_CMD_COLLECTOR_BELT]),
                    round(st.gate_gravel_pos, 3), round(st.gate_sand_pos, 3),
                    round(st.hopper_total_kg, 2), round(st.belt_inflight_kg, 2),
                    round(st.contamination_pct, 3), round(st.mixer_current_a, 2), batch_count,
                ])

            if elapsed - last_print >= 0.5:
                last_print = elapsed
                step_name = PlcStep(plc_step).name if plc_step in PlcStep._value2member_map_ else str(plc_step)
                fault_name = FaultCode(fault_code).name if fault_code in FaultCode._value2member_map_ else str(fault_code)
                mat_name = MaterialState(ai_state).name if ai_state in MaterialState._value2member_map_ else str(ai_state)
                print(
                    f"t={elapsed:5.1f}s | Step={step_name:14s} | Fault={fault_name:14s} | "
                    f"AI={mat_name:6s} | Gates(G/S)={st.gate_gravel_pos:.1f}/{st.gate_sand_pos:.1f} | "
                    f"Hopper={st.hopper_total_kg:5.1f}kg (in-flight {st.belt_inflight_kg:4.1f}kg) | "
                    f"Contam={st.contamination_pct:4.1f}% | Batches={batch_count}"
                )

            sleep_s = dt - (time.perf_counter() - loop_t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        if csv_file:
            csv_file.close()
        client.close()


def main() -> None:
    p = argparse.ArgumentParser(description="CoppeliaSim / Process Physics Plant Bridge")
    p.add_argument("--mode", choices=("coppelia", "headless"), default="headless")
    p.add_argument("--host", default=MODBUS_HOST)
    p.add_argument("--port", type=int, default=MODBUS_PORT)
    p.add_argument("--zmq-port", type=int, default=23000)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--log-csv", type=Path, default=None)
    p.add_argument("--load-obj", action="store_true")
    args = p.parse_args()
    run_plant_bridge(args.mode, args.host, args.port, args.zmq_port, args.dt, args.duration, args.log_csv, args.load_obj)


if __name__ == "__main__":
    main()
