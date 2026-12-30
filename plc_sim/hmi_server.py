"""Emulate3D-style Live Tag Browser & SCADA Process HMI over Modbus TCP.

Connects to either:
  - Local Soft-PLC (`--port 5020`, default)
  - OpenPLC v3 Docker Runtime (`--port 502`)

Opens a live industrial operator & virtual-commissioning console at:
  http://127.0.0.1:8090
"""
from __future__ import annotations

import argparse
import threading
import time
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from pymodbus.client import ModbusTcpClient

from tags import (
    COIL_NAMES,
    ControlMode,
    FaultCode,
    HMI_BIT_AUTO_ENABLE,
    HMI_BIT_FAULT_RESET,
    HR_AI_MATERIAL_STATE,
    HR_HMI_CMD_WORD,
    HR_PLANT_SENSOR_WORD,
    HR_PLC_CONTROL_MODE,
    HR_PLC_FAULT_CODE,
    HR_PLC_TARGET_KG,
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
    unpack_bit,
)


class ModbusGateway:
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self._lock = threading.Lock()
        self._client = ModbusTcpClient(host=host, port=port, timeout=1.5)
        self._hb = 1
        self.override_ai: int | None = None
        self.freeze_watchdog: bool = False
        self.estop_pressed: bool = False

    def _ensure(self) -> bool:
        if not self._client.connected:
            return bool(self._client.connect())
        return True

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            t0 = time.perf_counter()
            if not self._ensure():
                return {"connected": False, "error": f"Cannot reach PLC at {self.host}:{self.port}"}

            # Optional HMI-level Vision override / fault injection
            if self.override_ai is not None:
                if not self.freeze_watchdog:
                    self._hb = (self._hb + 1) & 0xFFFF
                self._client.write_registers(
                    address=HR_AI_MATERIAL_STATE,
                    values=[int(self.override_ai), 930, self._hb],
                )

            rc = self._client.read_coils(address=0, count=8)
            rr_in = self._client.read_holding_registers(address=HR_AI_MATERIAL_STATE, count=10)
            rr_tel = self._client.read_holding_registers(address=HR_PLC_FAULT_CODE, count=10)
            rtt_ms = (time.perf_counter() - t0) * 1000.0

            if rc.isError() or rr_in.isError() or rr_tel.isError():
                return {"connected": False, "error": "Modbus read error"}

            coils = [bool(b) for b in rc.bits[:8]]
            mw_in = [int(x) for x in rr_in.registers]
            mw_tel = [int(x) for x in rr_tel.registers]

            # If operator pressed E-Stop in HMI, force bit 6 low in %MW3
            if self.estop_pressed and unpack_bit(mw_in[3], SENSOR_BIT_ESTOP_OK):
                mw_in[3] &= ~(1 << SENSOR_BIT_ESTOP_OK)
                self._client.write_register(address=HR_PLANT_SENSOR_WORD, value=mw_in[3])

            sw = mw_in[3]
            hmi_w = mw_in[9]
            ai_state = mw_in[0]
            fault_code = mw_tel[0]
            step_code = mw_tel[1]
            ctrl_mode = mw_tel[9]

            def _enum_name(cls, val):
                return cls(val).name if val in cls._value2member_map_ else str(val)

            tags_table = []
            for idx, label in COIL_NAMES.items():
                tags_table.append({
                    "addr": f"%QX0.{idx} (Coil {idx})",
                    "name": label.split(" (")[0],
                    "dir": "OUT",
                    "type": "BOOL",
                    "value": coils[idx],
                })

            mw_specs = [
                ("%MW0 (HR 1024)", "AI_Material_State", "IN", "ENUM", f"{ai_state} ({_enum_name(MaterialState, ai_state)})"),
                ("%MW1 (HR 1025)", "AI_Confidence", "IN", "UINT", f"{mw_in[1] / 10.0:.1f} %"),
                ("%MW2 (HR 1026)", "AI_Heartbeat", "IN", "UINT", mw_in[2]),
                ("%MW3 (HR 1027)", "SNS_Truck_Present", "IN", "BOOL", unpack_bit(sw, SENSOR_BIT_TRUCK_PRESENT)),
                ("%MW3.1", "LS_Gravel_Gate_Open", "IN", "BOOL", unpack_bit(sw, SENSOR_BIT_LS_GRAVEL_OPEN)),
                ("%MW3.2", "LS_Sand_Gate_Open", "IN", "BOOL", unpack_bit(sw, SENSOR_BIT_LS_SAND_OPEN)),
                ("%MW3.6", "ESTOP_Healthy (NC)", "IN", "BOOL", unpack_bit(sw, SENSOR_BIT_ESTOP_OK)),
                ("%MW4 (HR 1028)", "Weigh_Hopper_Kg", "IN", "UINT", f"{mw_in[4]} kg"),
                ("%MW5 (HR 1029)", "Bin1_Gravel_Level", "IN", "UINT", f"{mw_in[5] / 10.0:.1f} %"),
                ("%MW6 (HR 1030)", "Bin2_Sand_Level", "IN", "UINT", f"{mw_in[6] / 10.0:.1f} %"),
                ("%MW7 (HR 1031)", "Mixer_Current", "IN", "UINT", f"{mw_in[7] / 10.0:.1f} A"),
                ("%MW8 (HR 1032)", "Contamination_Pct", "IN", "UINT", f"{mw_in[8] / 10.0:.1f} %"),
                ("%MW10 (HR 1034)", "PLC_Fault_Code", "OUT", "ENUM", f"{fault_code} ({_enum_name(FaultCode, fault_code)})"),
                ("%MW11 (HR 1035)", "PLC_Step", "OUT", "ENUM", f"{step_code} ({_enum_name(PlcStep, step_code)})"),
                ("%MW12 (HR 1036)", "PLC_Stable_Timer", "OUT", "UINT", f"{mw_tel[2]} ms"),
                ("%MW13 (HR 1037)", "PLC_Batch_Count", "OUT", "UINT", mw_tel[3]),
                ("%MW14 (HR 1038)", "PLC_Target_Kg", "CFG", "UINT", f"{mw_tel[4]} kg"),
                ("%MW15 (HR 1039)", "InFlight_Gravel_Kg", "CFG", "UINT", f"{mw_tel[5]} kg"),
                ("%MW18 (HR 1042)", "InFlight_Sand_Kg", "CFG", "UINT", f"{mw_tel[8]} kg"),
                ("%MW19 (HR 1043)", "PLC_Control_Mode", "CFG", "ENUM", f"{ctrl_mode} ({_enum_name(ControlMode, ctrl_mode)})"),
            ]
            for addr, name, direction, dtype, val in mw_specs:
                tags_table.append({"addr": addr, "name": name, "dir": direction, "type": dtype, "value": val})

            return {
                "connected": True,
                "plc_endpoint": f"{self.host}:{self.port}",
                "rtt_ms": round(rtt_ms, 2),
                "coils": coils,
                "step": _enum_name(PlcStep, step_code),
                "fault": _enum_name(FaultCode, fault_code),
                "fault_code": fault_code,
                "ai_state": _enum_name(MaterialState, ai_state),
                "ai_state_code": ai_state,
                "ai_conf_pct": round(mw_in[1] / 10.0, 1),
                "hopper_kg": mw_in[4],
                "target_kg": mw_tel[4] or 500,
                "bin1_pct": round(mw_in[5] / 10.0, 1),
                "bin2_pct": round(mw_in[6] / 10.0, 1),
                "mixer_a": round(mw_in[7] / 10.0, 1),
                "contam_pct": round(mw_in[8] / 10.0, 1),
                "stable_ms": mw_tel[2],
                "batch_count": mw_tel[3],
                "control_mode": ctrl_mode,
                "control_mode_name": _enum_name(ControlMode, ctrl_mode),
                "auto_enabled": unpack_bit(hmi_w, HMI_BIT_AUTO_ENABLE),
                "estop_ok": unpack_bit(sw, SENSOR_BIT_ESTOP_OK),
                "ls_gravel": unpack_bit(sw, SENSOR_BIT_LS_GRAVEL_OPEN),
                "ls_sand": unpack_bit(sw, SENSOR_BIT_LS_SAND_OPEN),
                "override_ai": self.override_ai,
                "freeze_watchdog": self.freeze_watchdog,
                "estop_pressed": self.estop_pressed,
                "tags": tags_table,
            }

    def command(self, action: str, value: int = 0) -> dict[str, Any]:
        with self._lock:
            if not self._ensure():
                return {"ok": False, "error": "PLC disconnected"}
            if action == "set_control_mode":
                self._client.write_register(address=HR_PLC_CONTROL_MODE, value=int(value))
            elif action == "set_target_kg":
                self._client.write_register(address=HR_PLC_TARGET_KG, value=max(100, min(1000, int(value))))
            elif action == "auto_toggle":
                self._client.write_register(address=HR_HMI_CMD_WORD, value=pack_bits({HMI_BIT_AUTO_ENABLE: bool(value)}))
            elif action == "reset_fault":
                self.estop_pressed = False
                self.freeze_watchdog = False
                if self.override_ai in (MaterialState.MIXED, MaterialState.AMBIGUOUS):
                    self.override_ai = MaterialState.NONE
                # Pulse Fault Reset bit while keeping Auto enabled
                self._client.write_register(
                    address=HR_HMI_CMD_WORD,
                    value=pack_bits({HMI_BIT_AUTO_ENABLE: True, HMI_BIT_FAULT_RESET: True}),
                )
                time.sleep(0.12)
                self._client.write_register(
                    address=HR_HMI_CMD_WORD,
                    value=pack_bits({HMI_BIT_AUTO_ENABLE: True, HMI_BIT_FAULT_RESET: False}),
                )
            elif action == "inject_ai":
                self.override_ai = None if value < 0 else int(value)
                self.freeze_watchdog = False
            elif action == "toggle_watchdog_freeze":
                if self.override_ai is None:
                    self.override_ai = int(MaterialState.GRAVEL)
                self.freeze_watchdog = not self.freeze_watchdog
            elif action == "toggle_estop":
                self.estop_pressed = not self.estop_pressed
                rr = self._client.read_holding_registers(address=HR_PLANT_SENSOR_WORD, count=1)
                if not rr.isError():
                    sw = int(rr.registers[0])
                    if self.estop_pressed:
                        sw &= ~(1 << SENSOR_BIT_ESTOP_OK)
                    else:
                        sw |= 1 << SENSOR_BIT_ESTOP_OK
                    self._client.write_register(address=HR_PLANT_SENSOR_WORD, value=sw)
            return {"ok": True}


class CmdReq(BaseModel):
    action: str
    value: int = 0


HTML_PAGE = """<!doctype html>
<html lang="th">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Aggregate Virtual Commissioning — Live PLC Tag Browser & Process HMI</title>
<style>
  :root {
    --bg: #f4f6f8; --card: #ffffff; --ink: #18212b; --muted: #607080; --line: #dde3ea;
    --green: #1ea84c; --red: #d93838; --amber: #d9822b; --blue: #1e6fd9;
  }
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--ink); }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 12px 20px; background: #14202e; color: #fff; border-bottom: 3px solid var(--blue);
  }
  header h1 { margin: 0; font-size: 16px; font-weight: 600; letter-spacing: 0.2px; }
  .pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #233447; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: #888; }
  .dot.ok { background: #2ee06e; box-shadow: 0 0 8px #2ee06e; }
  .dot.err { background: #ff4d4d; box-shadow: 0 0 8px #ff4d4d; }
  .grid {
    display: grid; grid-template-columns: 1.25fr 1fr; gap: 14px; padding: 14px; max-width: 1520px; margin: 0 auto;
  }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }
  .card h2 { margin: 0 0 10px; font-size: 14px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }
  .kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 12px; }
  .kpi { background: #f8fafc; border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; }
  .kpi .lbl { font-size: 11px; color: var(--muted); }
  .kpi .val { font-size: 18px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .controls { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
  button {
    border: 1px solid var(--line); background: #fff; color: var(--ink); padding: 7px 11px;
    border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer; transition: 0.12s;
  }
  button:hover { background: #eef3f8; }
  button.active { background: var(--blue); color: #fff; border-color: var(--blue); }
  button.danger { background: #fff1f1; color: var(--red); border-color: #f4b6b6; }
  button.danger.active { background: var(--red); color: #fff; }
  button.ok { background: #eefaf2; color: var(--green); border-color: #b7e6c7; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 5px 7px; border-bottom: 1px solid #edf1f5; text-align: left; font-family: 'Cascadia Mono', Consolas, monospace; }
  th { background: #f5f7fa; color: var(--muted); font-size: 11px; position: sticky; top: 0; }
  .tag-wrap { max-height: 520px; overflow-y: auto; border: 1px solid var(--line); border-radius: 6px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-weight: 700; font-size: 11px; }
  .b-on { background: #1ea84c; color: #fff; }
  .b-off { background: #e8edf2; color: #5b6b7a; }
  .b-alarm { background: #d93838; color: #fff; }
  .b-dir { background: #edf3fb; color: #1e6fd9; font-size: 10px; }
  svg { width: 100%; height: auto; display: block; background: #fbfcfd; border: 1px solid var(--line); border-radius: 8px; }
  .section-lbl { font-size: 11px; font-weight: 700; color: var(--muted); margin: 10px 0 4px; text-transform: uppercase; }
</style>
</head>
<body>
<header>
  <h1>Aggregate Batching Virtual Commissioning — Live PLC Tag Browser & Process Physics HMI</h1>
  <div style="display:flex;gap:10px;align-items:center;">
    <span class="pill"><span id="conn-dot" class="dot"></span><span id="conn-txt">Connecting...</span></span>
    <span class="pill" id="rtt-pill">Modbus RTT: -- ms</span>
  </div>
</header>

<div class="grid">
  <!-- LEFT: Live Process Physics Schematic + Controls -->
  <div class="card">
    <h2>
      <span>Process Physics Schematic (Centrale a Beton)</span>
      <span id="step-badge" class="badge b-off">IDLE</span>
    </h2>

    <div class="kpi-row">
      <div class="kpi"><div class="lbl">Vision AI State</div><div class="val" id="k-ai">--</div></div>
      <div class="kpi"><div class="lbl">Weigh Hopper Load Cell</div><div class="val" id="k-kg">0 / 500 kg</div></div>
      <div class="kpi"><div class="lbl">Batches Completed</div><div class="val" id="k-batch">0</div></div>
      <div class="kpi"><div class="lbl">Contamination</div><div class="val" id="k-contam">0.0%</div></div>
    </div>

    <svg viewBox="0 0 760 390">
      <!-- Bin 1 Gravel -->
      <rect x="70" y="30" width="140" height="105" rx="6" fill="#eef1f5" stroke="#5b6673" stroke-width="2"/>
      <rect id="bin1-fill" x="72" y="50" width="136" height="83" fill="#7c8794" opacity="0.85"/>
      <text x="140" y="22" text-anchor="middle" font-size="13" font-weight="700" fill="#334">BIN 1: GRAVEL</text>
      <text id="bin1-txt" x="140" y="90" text-anchor="middle" font-size="13" font-weight="700" fill="#fff">80%</text>
      <!-- Gate 1 -->
      <rect id="gate1-bar" x="95" y="136" width="90" height="12" rx="3" fill="#d93838"/>
      <text x="140" y="162" text-anchor="middle" font-size="11" fill="#445">Gate 1 (%QX0.0)</text>

      <!-- Bin 2 Sand -->
      <rect x="260" y="30" width="140" height="105" rx="6" fill="#fbf6ea" stroke="#9e7b2f" stroke-width="2"/>
      <rect id="bin2-fill" x="262" y="50" width="136" height="83" fill="#d9a841" opacity="0.88"/>
      <text x="330" y="22" text-anchor="middle" font-size="13" font-weight="700" fill="#7a5b14">BIN 2: SAND</text>
      <text id="bin2-txt" x="330" y="90" text-anchor="middle" font-size="13" font-weight="700" fill="#fff">80%</text>
      <!-- Gate 2 -->
      <rect id="gate2-bar" x="285" y="136" width="90" height="12" rx="3" fill="#d93838"/>
      <text x="330" y="162" text-anchor="middle" font-size="11" fill="#445">Gate 2 (%QX0.1)</text>

      <!-- Feeder Belt -->
      <rect id="belt-feeder" x="55" y="185" width="365" height="24" rx="12" fill="#3a4552" stroke="#1e2730" stroke-width="2"/>
      <text x="237" y="201" text-anchor="middle" font-size="11" font-weight="700" fill="#fff">FEEDER BELT (%QX0.2)</text>

      <!-- Collector Belt -->
      <rect id="belt-collector" x="220" y="226" width="315" height="24" rx="12" fill="#3a4552" stroke="#1e2730" stroke-width="2"/>
      <text x="377" y="242" text-anchor="middle" font-size="11" font-weight="700" fill="#fff">COLLECTOR BELT — L=4.8m, v=1.6m/s (%QX0.3)</text>

      <!-- Weigh Hopper -->
      <polygon points="510,255 640,255 615,345 535,345" fill="#eaf1fa" stroke="#1e6fd9" stroke-width="2.5"/>
      <rect id="hopper-fill" x="536" y="344" width="78" height="0" fill="#1e6fd9" opacity="0.75"/>
      <text x="575" y="366" text-anchor="middle" font-size="12" font-weight="700" fill="#1e6fd9">WEIGH HOPPER</text>
      <text id="hopper-txt" x="575" y="305" text-anchor="middle" font-size="14" font-weight="700" fill="#102542">0 kg</text>

      <!-- Skip Hoist & Mixer -->
      <rect id="mixer-box" x="655" y="65" width="82" height="70" rx="8" fill="#e5ecf4" stroke="#42556b" stroke-width="2"/>
      <text x="696" y="96" text-anchor="middle" font-size="12" font-weight="700" fill="#233">MIXER</text>
      <text id="mixer-txt" x="696" y="114" text-anchor="middle" font-size="11" fill="#556">0.0 A</text>
      <rect id="skip-box" x="670" y="240" width="50" height="36" rx="4" fill="#f0ad4e" stroke="#8a5a10" stroke-width="2"/>
      <text x="695" y="262" text-anchor="middle" font-size="10" font-weight="700" fill="#3a2500">SKIP</text>

      <!-- Stack Tower Lamps -->
      <rect x="20" y="265" width="38" height="84" rx="6" fill="#222a33"/>
      <circle id="lamp-red" cx="39" cy="288" r="12" fill="#4b1a1a"/>
      <circle id="lamp-green" cx="39" cy="324" r="12" fill="#164224"/>
      <text x="39" y="365" text-anchor="middle" font-size="10" fill="#556">STACK</text>

      <!-- Status Banner inside SVG -->
      <text id="fault-banner" x="235" y="315" text-anchor="middle" font-size="14" font-weight="700" fill="#1ea84c">SYSTEM HEALTHY — SAFETY INTERLOCKS ARMED</text>
      <text id="mode-banner" x="235" y="338" text-anchor="middle" font-size="12" fill="#556">Control Mode: S2_VISION_ADAPTIVE</text>
    </svg>

    <div class="section-lbl">1. PLC Batching Control Strategy (%MW19)</div>
    <div class="controls">
      <button id="m0" onclick="sendCmd('set_control_mode', 0)">S0 Naive (No In-Flight Comp.)</button>
      <button id="m1" onclick="sendCmd('set_control_mode', 1)">S1 Fixed Mean (193 kg)</button>
      <button id="m2" onclick="sendCmd('set_control_mode', 2)">S2 Vision-Adaptive Beverloo (Proposed)</button>
    </div>

    <div class="section-lbl">2. Vision AI Override & Safety Fault Injection (Demo Live)</div>
    <div class="controls">
      <button id="ai-ext" onclick="sendCmd('inject_ai', -1)">Follow External Vision Bridge</button>
      <button id="ai-1" onclick="sendCmd('inject_ai', 1)">Inject GRAVEL</button>
      <button id="ai-2" onclick="sendCmd('inject_ai', 2)">Inject SAND</button>
      <button id="ai-3" class="danger" onclick="sendCmd('inject_ai', 3)">Inject MIXED (Fail-Safe)</button>
      <button id="ai-4" class="danger" onclick="sendCmd('inject_ai', 4)">Inject AMBIGUOUS</button>
      <button id="btn-wd" class="danger" onclick="sendCmd('toggle_watchdog_freeze', 1)">Freeze Watchdog</button>
      <button id="btn-estop" class="danger" onclick="sendCmd('toggle_estop', 1)">E-STOP</button>
      <button class="ok" onclick="sendCmd('reset_fault', 1)">Operator Reset Fault</button>
    </div>
  </div>

  <!-- RIGHT: Emulate3D-style Live Tag Browser -->
  <div class="card">
    <h2>
      <span>Live PLC Tag Browser (OpenPLC / Modbus TCP)</span>
      <span id="scan-txt" style="font-size:11px;font-weight:600;color:#1e6fd9;">--</span>
    </h2>
    <div class="tag-wrap">
      <table>
        <thead>
          <tr><th>PLC Address</th><th>Tag Name</th><th>Dir</th><th>Value</th></tr>
        </thead>
        <tbody id="tag-body"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
async function sendCmd(action, value) {
  await fetch('/api/cmd', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action, value})
  });
}

function fmtVal(t) {
  if (t.type === 'BOOL') {
    const isAlarm = t.name.includes('Alarm') && t.value;
    const cls = isAlarm ? 'b-alarm' : (t.value ? 'b-on' : 'b-off');
    return `<span class="badge ${cls}">${t.value ? 'TRUE' : 'FALSE'}</span>`;
  }
  return `<span>${t.value}</span>`;
}

async function poll() {
  try {
    const r = await fetch('/api/state');
    const d = await r.json();
    const dot = document.getElementById('conn-dot');
    const txt = document.getElementById('conn-txt');
    if (!d.connected) {
      dot.className = 'dot err'; txt.textContent = d.error || 'Disconnected';
      return;
    }
    dot.className = 'dot ok';
    txt.textContent = `PLC ${d.plc_endpoint}`;
    document.getElementById('rtt-pill').textContent = `Modbus RTT: ${d.rtt_ms.toFixed(2)} ms`;
    document.getElementById('scan-txt').textContent = `Mode: ${d.control_mode_name}`;

    // KPIs
    document.getElementById('k-ai').textContent = `${d.ai_state} (${d.ai_conf_pct}%)`;
    document.getElementById('k-kg').textContent = `${d.hopper_kg} / ${d.target_kg} kg`;
    document.getElementById('k-batch').textContent = d.batch_count;
    document.getElementById('k-contam').textContent = `${d.contam_pct.toFixed(1)}%`;

    const sb = document.getElementById('step-badge');
    sb.textContent = d.step;
    sb.className = 'badge ' + (d.fault_code ? 'b-alarm' : (d.step === 'IDLE' ? 'b-off' : 'b-on'));

    // SVG live updates
    const b1h = Math.max(4, Math.min(100, d.bin1_pct)) * 1.01;
    const b2h = Math.max(4, Math.min(100, d.bin2_pct)) * 1.01;
    document.getElementById('bin1-fill').setAttribute('y', (133 - b1h).toFixed(1));
    document.getElementById('bin1-fill').setAttribute('height', b1h.toFixed(1));
    document.getElementById('bin1-txt').textContent = `${d.bin1_pct.toFixed(1)}%`;
    document.getElementById('bin2-fill').setAttribute('y', (133 - b2h).toFixed(1));
    document.getElementById('bin2-fill').setAttribute('height', b2h.toFixed(1));
    document.getElementById('bin2-txt').textContent = `${d.bin2_pct.toFixed(1)}%`;

    document.getElementById('gate1-bar').setAttribute('fill', d.coils[0] ? '#1ea84c' : '#d93838');
    document.getElementById('gate1-bar').setAttribute('x', d.coils[0] ? '60' : '95');
    document.getElementById('gate2-bar').setAttribute('fill', d.coils[1] ? '#1ea84c' : '#d93838');
    document.getElementById('gate2-bar').setAttribute('x', d.coils[1] ? '320' : '285');
    document.getElementById('belt-feeder').setAttribute('fill', d.coils[2] ? '#1e6fd9' : '#3a4552');
    document.getElementById('belt-collector').setAttribute('fill', d.coils[3] ? '#1e6fd9' : '#3a4552');

    const hf = Math.min(1.0, d.hopper_kg / Math.max(1, d.target_kg)) * 84;
    document.getElementById('hopper-fill').setAttribute('y', (344 - hf).toFixed(1));
    document.getElementById('hopper-fill').setAttribute('height', hf.toFixed(1));
    document.getElementById('hopper-txt').textContent = `${d.hopper_kg} kg`;

    document.getElementById('skip-box').setAttribute('y', d.coils[4] ? '115' : '240');
    document.getElementById('mixer-box').setAttribute('fill', d.coils[5] ? '#d6e9ff' : '#e5ecf4');
    document.getElementById('mixer-txt').textContent = `${d.mixer_a.toFixed(1)} A`;

    document.getElementById('lamp-green').setAttribute('fill', d.coils[6] ? '#2ee06e' : '#164224');
    document.getElementById('lamp-red').setAttribute('fill', d.coils[7] ? '#ff3b3b' : '#4b1a1a');

    const fb = document.getElementById('fault-banner');
    if (d.fault_code) {
      fb.textContent = `INTERLOCK TRIPPED: ${d.fault} — ALL GATES LOCKED`;
      fb.setAttribute('fill', '#d93838');
    } else {
      fb.textContent = `SYSTEM HEALTHY — STEP: ${d.step} (Stable ${d.stable_ms} ms)`;
      fb.setAttribute('fill', '#1ea84c');
    }
    document.getElementById('mode-banner').textContent = `Control Mode: ${d.control_mode_name} | Target: ${d.target_kg} kg`;

    // Highlight active control & override buttons
    [0,1,2].forEach(m => document.getElementById('m'+m).className = (d.control_mode === m ? 'active' : ''));
    document.getElementById('ai-ext').className = (d.override_ai === null ? 'active' : '');
    [1,2,3,4].forEach(v => {
      const el = document.getElementById('ai-'+v);
      const base = (v >= 3) ? 'danger' : '';
      el.className = base + (d.override_ai === v ? ' active' : '');
    });
    document.getElementById('btn-wd').className = 'danger' + (d.freeze_watchdog ? ' active' : '');
    document.getElementById('btn-estop').className = 'danger' + (d.estop_pressed ? ' active' : '');

    // Render Tag Browser table
    document.getElementById('tag-body').innerHTML = d.tags.map(t =>
      `<tr><td>${t.addr}</td><td>${t.name}</td><td><span class="badge b-dir">${t.dir}</span></td><td>${fmtVal(t)}</td></tr>`
    ).join('');
  } catch (e) {}
}

setInterval(poll, 200);
poll();
</script>
</body>
</html>
"""


def create_app(host: str, port: int) -> FastAPI:
    app = FastAPI(title="Aggregate Virtual Commissioning HMI")
    gw = ModbusGateway(host, port)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return HTML_PAGE

    @app.get("/api/state")
    def state() -> dict[str, Any]:
        return gw.snapshot()

    @app.post("/api/cmd")
    def cmd(req: CmdReq) -> dict[str, Any]:
        return gw.command(req.action, req.value)

    return app


def main() -> None:
    p = argparse.ArgumentParser(description="Live Emulate3D-style Tag Browser & Process HMI")
    p.add_argument("--plc-host", default=MODBUS_HOST)
    p.add_argument("--plc-port", type=int, default=MODBUS_PORT)
    p.add_argument("--ui-host", default="127.0.0.1")
    p.add_argument("--ui-port", type=int, default=8090)
    args = p.parse_args()

    print(f"[HMI] Connecting to PLC {args.plc_host}:{args.plc_port}")
    print(f"[HMI] Open Live Tag Browser at http://{args.ui_host}:{args.ui_port}")
    app = create_app(args.plc_host, args.plc_port)
    uvicorn.run(app, host=args.ui_host, port=args.ui_port, log_level="warning")


if __name__ == "__main__":
    main()
