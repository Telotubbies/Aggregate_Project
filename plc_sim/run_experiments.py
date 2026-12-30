"""Chapter 4 Virtual Commissioning Experiment Suite (Control + Safety Interlocks).

Runs deterministic closed-loop experiments coupling:
  - Real YOLO26-seg temporal state streams (`5d81688a` Gravel, `0a48349e` Sand, `32842c3f` Mixed)
  - IEC 61131-3 PLC Logic (`BatchingPlcLogic` mirroring `openplc/batching_plc.st`)
  - First-Principles Batching Plant Physics (`BatchingPlantPhysics`: Beverloo + FIFO Belt Delay)

Outputs in `plc_sim/results/`:
  - `experiment_summary.csv`
  - `fig01_batch_control_comparison.png`
  - `fig02_safety_interlocks.png`
  - `THESIS_RESULTS_SUMMARY.md`
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from process_physics import BatchingPlantPhysics, GRAVEL_PROPS, SAND_PROPS
from soft_plc_server import BatchingPlcLogic, build_datastore
from tags import (
    COIL_CMD_COLLECTOR_BELT,
    COIL_CMD_FEEDER_BELT,
    COIL_CMD_GRAVEL_GATE,
    COIL_CMD_SAND_GATE,
    COIL_LAMP_RED_ALARM,
    ControlMode,
    FaultCode,
    HR_AI_MATERIAL_STATE,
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

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
TEMPORAL_DIR = ROOT.parent / "implement" / "research" / "outputs" / "04_holdout" / "temporal"

STATE_MAP = {
    "none": MaterialState.NONE,
    "gravel": MaterialState.GRAVEL,
    "sand": MaterialState.SAND,
    "mixed": MaterialState.MIXED,
    "ambiguous": MaterialState.AMBIGUOUS,
}


def load_clip(clip: str) -> list[int]:
    rows = list(csv.DictReader((TEMPORAL_DIR / f"pred_states_{clip}.csv").open(encoding="utf-8")))
    return [int(STATE_MAP.get(r["state_smoothed"].strip().lower(), MaterialState.NONE)) for r in rows]


def simulate_run(
    name: str,
    control_mode: ControlMode,
    vision_fn,
    sensor_override_fn=None,
    target_kg: int = 500,
    max_s: float = 22.0,
    dt: float = 0.05,
) -> tuple[dict, dict[str, list]]:
    ctx = build_datastore(target_kg=target_kg, inflight_gravel_kg=160, inflight_sand_kg=226, control_mode=control_mode)
    slave = ctx[0]
    logic = BatchingPlcLogic(target_kg=target_kg, inflight_gravel_kg=160, inflight_sand_kg=226, control_mode=control_mode)
    physics = BatchingPlantPhysics()

    trace: dict[str, list] = {
        "t": [], "hopper_kg": [], "inflight_kg": [], "gate_g": [], "gate_s": [],
        "cmd_g": [], "cmd_s": [], "alarm": [], "step": [], "fault": [], "ai_state": [],
    }

    peak_kg = 0.0
    final_batch_kg = 0.0
    max_contam = 0.0
    mutex_viol = False
    fault_trip_t = None
    batches = 0

    for k in range(int(max_s / dt)):
        t = k * dt
        ai_state, ai_conf, ai_hb = vision_fn(t, k)
        slave.setValues(3, HR_AI_MATERIAL_STATE, [int(ai_state), int(ai_conf * 1000), int(ai_hb) & 0xFFFF])

        logic.scan(slave, dt)
        coils = list(slave.getValues(1, 0, 8))
        tel = slave.getValues(3, HR_PLC_FAULT_CODE, 8)
        fault_code = int(tel[0])
        step_code = int(tel[1])
        batches = int(tel[3])
        active_mat = int(tel[6])

        if coils[COIL_CMD_GRAVEL_GATE] and coils[COIL_CMD_SAND_GATE]:
            mutex_viol = True
        if fault_code != FaultCode.OK and fault_trip_t is None:
            fault_trip_t = t

        diag = physics.step(coils, dt, expected_material=active_mat or ai_state)
        st = physics.state
        peak_kg = max(peak_kg, st.hopper_total_kg)
        if step_code == PlcStep.BATCH_COMPLETE and final_batch_kg == 0.0:
            final_batch_kg = st.hopper_total_kg
        max_contam = max(max_contam, st.contamination_pct)

        flags = {
            SENSOR_BIT_TRUCK_PRESENT: True,
            SENSOR_BIT_LS_GRAVEL_OPEN: st.ls_gravel_open,
            SENSOR_BIT_LS_SAND_OPEN: st.ls_sand_open,
            SENSOR_BIT_SILO_GRAVEL_FULL: st.silo_gravel_full,
            SENSOR_BIT_SILO_SAND_FULL: st.silo_sand_full,
            SENSOR_BIT_HOPPER_OVERLOAD: diag["overload"],
            SENSOR_BIT_ESTOP_OK: True,
        }
        if sensor_override_fn is not None:
            sensor_override_fn(t, flags)

        slave.setValues(
            3,
            HR_PLANT_SENSOR_WORD,
            [
                pack_bits(flags),
                min(65535, int(round(st.hopper_total_kg))),
                min(1000, int(round(1000.0 * st.bin_gravel_kg / st.bin_capacity_kg))),
                min(1000, int(round(1000.0 * st.bin_sand_kg / st.bin_capacity_kg))),
                min(65535, int(round(st.mixer_current_a * 10.0))),
                min(1000, int(round(st.contamination_pct * 10.0))),
            ],
        )

        trace["t"].append(t)
        trace["hopper_kg"].append(st.hopper_total_kg)
        trace["inflight_kg"].append(st.belt_inflight_kg)
        trace["gate_g"].append(st.gate_gravel_pos)
        trace["gate_s"].append(st.gate_sand_pos)
        trace["cmd_g"].append(int(coils[COIL_CMD_GRAVEL_GATE]))
        trace["cmd_s"].append(int(coils[COIL_CMD_SAND_GATE]))
        trace["alarm"].append(int(coils[COIL_LAMP_RED_ALARM]))
        trace["step"].append(step_code)
        trace["fault"].append(fault_code)
        trace["ai_state"].append(int(ai_state))

        if batches >= 1 and step_code == PlcStep.IDLE:
            break

    batch_kg = final_batch_kg if final_batch_kg > 0 else peak_kg
    err_kg = batch_kg - target_kg if batches >= 1 else 0.0
    err_pct = 100.0 * err_kg / target_kg if batches >= 1 else 0.0

    summary = {
        "experiment": name,
        "control_mode": control_mode.name,
        "target_kg": target_kg,
        "final_batch_kg": round(batch_kg, 2),
        "error_kg": round(err_kg, 2),
        "error_pct": round(err_pct, 2),
        "contamination_pct": round(max_contam, 3),
        "batches_completed": batches,
        "final_fault": FaultCode(trace["fault"][-1]).name,
        "fault_trip_t_s": round(fault_trip_t, 3) if fault_trip_t is not None else "",
        "mutex_ok": not mutex_viol,
    }
    return summary, trace


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    gravel_seq = load_clip("5d81688a")
    sand_seq = load_clip("0a48349e")
    mixed_clip_seq = load_clip("32842c3f")

    def seq_fn(seq):
        return lambda t, k: (seq[min(len(seq) - 1, int(t * 10))], 0.92, k + 1)

    summaries = []
    ctrl_traces = {}

    # 1. Batching Control Ablation: S0 Naive vs S1 Fixed vs S2 Vision-Adaptive
    for mat_label, seq in (("Gravel (5d81688a)", gravel_seq), ("Sand (0a48349e)", sand_seq)):
        for mode in (ControlMode.S0_NAIVE, ControlMode.S1_FIXED, ControlMode.S2_VISION_ADAPTIVE):
            exp_name = f"{mat_label.split()[0]}_{mode.name}"
            s, tr = simulate_run(exp_name, mode, seq_fn(seq), max_s=24.0)
            summaries.append(s)
            ctrl_traces[(mat_label, mode)] = (s, tr)

    # 2. Safety Interlock Verification Suite (using proposed S2 Vision-Adaptive)
    safety_cases = {}

    # Real clip 32842c3f (contains gravel -> mixed transitions)
    s_clip3, tr_clip3 = simulate_run("Safety_Clip_32842c3f_Mixed", ControlMode.S2_VISION_ADAPTIVE, seq_fn(mixed_clip_seq), max_s=16.0)
    summaries.append(s_clip3)
    safety_cases["Real Clip 32842c3f (Mixed Transition)"] = (s_clip3, tr_clip3, None)

    # Synthetic MIXED injection at t=3.5s (mid-feeding!)
    s_mix, tr_mix = simulate_run(
        "Safety_MidFeed_Mixed_Inject",
        ControlMode.S2_VISION_ADAPTIVE,
        lambda t, k: (MaterialState.GRAVEL if t < 3.5 else MaterialState.MIXED, 0.85, k + 1),
        max_s=8.0,
    )
    summaries.append(s_mix)
    safety_cases["Mid-Feed MIXED Material (t=3.5s)"] = (s_mix, tr_mix, 3.5)

    # Vision Watchdog freeze at t=3.5s
    s_wd, tr_wd = simulate_run(
        "Safety_Vision_Watchdog_Freeze",
        ControlMode.S2_VISION_ADAPTIVE,
        lambda t, k: (MaterialState.SAND, 0.90, k + 1 if t < 3.5 else 70),
        max_s=8.0,
    )
    summaries.append(s_wd)
    safety_cases["Vision Heartbeat Freeze (t=3.5s, 2.0s WD)"] = (s_wd, tr_wd, 3.5)

    # Hard E-Stop press at t=4.0s
    def estop_override(t: float, flags: dict[int, bool]) -> None:
        if t >= 4.0:
            flags[SENSOR_BIT_ESTOP_OK] = False

    s_es, tr_es = simulate_run(
        "Safety_Hard_EStop",
        ControlMode.S2_VISION_ADAPTIVE,
        seq_fn(gravel_seq),
        sensor_override_fn=estop_override,
        max_s=8.0,
    )
    summaries.append(s_es)
    safety_cases["Hard E-Stop Pressed (t=4.0s)"] = (s_es, tr_es, 4.0)

    # Write CSV summary
    csv_path = RES_DIR / "experiment_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        w.writeheader()
        w.writerows(summaries)

    # ── Figure 1: Control Strategy Comparison (S0 vs S1 vs S2) ───────────────
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=160)
    colors = {
        ControlMode.S0_NAIVE: ("#d9534f", "--", "S0 Naive (No In-Flight Comp.)"),
        ControlMode.S1_FIXED: ("#f0ad4e", "-.", "S1 Fixed Mean (193 kg)"),
        ControlMode.S2_VISION_ADAPTIVE: ("#1f77b4", "-", "S2 Vision-Adaptive Beverloo (Proposed)"),
    }

    for col, mat_label in enumerate(("Gravel (5d81688a)", "Sand (0a48349e)")):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        ax_top.axhline(500.0, color="#222222", linestyle=":", linewidth=1.4, label="Target Recipe (500 kg)")
        ax_top.axhspan(490.0, 510.0, color="#2ca02c", alpha=0.10, label="±2% Tolerance Band")

        for mode in (ControlMode.S0_NAIVE, ControlMode.S1_FIXED, ControlMode.S2_VISION_ADAPTIVE):
            s, tr = ctrl_traces[(mat_label, mode)]
            c, ls, lbl = colors[mode]
            ax_top.plot(tr["t"], tr["hopper_kg"], color=c, linestyle=ls, linewidth=2.0,
                        label=f"{lbl} -> {s['final_batch_kg']:.1f} kg ({s['error_pct']:+.1f}%)")
            ax_bot.plot(tr["t"], tr["inflight_kg"], color=c, linestyle=ls, linewidth=1.8, label=f"{mode.name} Belt In-Flight")

        ax_top.set_title(f"{mat_label} — Weigh Hopper Mass vs Target", fontweight="bold")
        ax_top.set_ylabel("Weigh Hopper Load Cell (kg)")
        ax_top.set_ylim(-20, 760)
        ax_top.legend(loc="upper left", fontsize=8.2)

        short_name = mat_label.split()[0]
        ax_bot.set_title(f"{short_name} — Belt In-Flight Mass (L=4.8 m, v=1.6 m/s)", fontweight="bold")
        ax_bot.set_xlabel("Simulation Time (s)")
        ax_bot.set_ylabel("Belt In-Flight Mass (kg)")
        ax_bot.legend(loc="upper right", fontsize=8.2)

    fig.suptitle(
        "Closed-Loop Batching Control: Naive vs Fixed vs Vision-Adaptive Beverloo Feedforward",
        fontsize=13, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig1_path = RES_DIR / "fig01_batch_control_comparison.png"
    fig.savefig(fig1_path)
    plt.close(fig)

    # ── Figure 2: Safety Interlock Verification ──────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.0), dpi=160, sharex=False)
    plot_items = [
        ("Mid-Feed MIXED Material (t=3.5s)", axes[0]),
        ("Vision Heartbeat Freeze (t=3.5s, 2.0s WD)", axes[1]),
        ("Hard E-Stop Pressed (t=4.0s)", axes[2]),
    ]
    for title, ax in plot_items:
        s, tr, inj_t = safety_cases[title]
        ax.plot(tr["t"], tr["gate_g"], color="#1f77b4", linewidth=2.0, label="Gate_Bin1_Gravel Pos (0..1)")
        ax.plot(tr["t"], tr["gate_s"], color="#e69f00", linewidth=2.0, label="Gate_Bin2_Sand Pos (0..1)")
        ax.plot(tr["t"], tr["alarm"], color="#d9534f", linestyle="--", linewidth=2.0, label="LAMP_Red_Alarm (%QX0.7)")
        if inj_t is not None:
            ax.axvline(inj_t, color="#555555", linestyle=":", linewidth=1.4, label=f"Fault Injected (t={inj_t:.1f}s)")
        if s["fault_trip_t_s"] != "":
            trip = float(s["fault_trip_t_s"])
            resp_ms = (trip - inj_t) * 1000.0 if inj_t is not None else 0.0
            ax.axvline(trip, color="#d9534f", linestyle="-.", linewidth=1.4,
                       label=f"PLC Fault Latch ({s['final_fault']} @ {trip:.2f}s, Δ={resp_ms:.0f} ms)")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Normalized State")
        ax.set_ylim(-0.08, 1.18)
        ax.legend(loc="upper left", fontsize=8.0, ncol=2, framealpha=0.92)
    axes[-1].set_xlabel("Simulation Time (s)")
    fig.suptitle("PLC Safety Interlock Verification (IEC 61131-3 Scan = 50 ms)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig2_path = RES_DIR / "fig02_safety_interlocks.png"
    fig.savefig(fig2_path)
    plt.close(fig)

    # ── Write Thesis-Ready Markdown Summary ──────────────────────────────────
    qg = GRAVEL_PROPS.max_flow_kg_s(0.22)
    qs = SAND_PROPS.max_flow_kg_s(0.22)
    md_lines = [
        "# ผลการทดลอง Virtual Commissioning (บทที่ 4)",
        "",
        "## 1. แบบจำลองฟิสิกส์ของกระบวนการ (First-Principles Process Physics)",
        "",
        "- **Beverloo Granular Flow Law** ที่ปากช่องปล่อยวัสดุขนาด $D = 0.22\\text{ m}$:",
        "  $$\\dot{m}_c = C \\rho_{b,c} \\sqrt{g}\\,(D - k d_{p,c})^{5/2}$$",
        f"  - **Gravel** ($\\rho_b = 1550\\text{{ kg/m}}^3, d_p = 20\\text{{ mm}}$): $\\dot{{m}}_g = {qg:.2f}\\text{{ kg/s}}$ → มวลค้างบนสายพานเชิงทฤษฎี $\\hat{{m}}_{{\\text{{inf}},g}} = \\dot{{m}}_g (L/v + t_{{\\text{{close}}}}/2) \\approx {qg * 3.5:.1f}\\text{{ kg}}$",
        f"  - **Sand** ($\\rho_b = 1600\\text{{ kg/m}}^3, d_p = 1.5\\text{{ mm}}$): $\\dot{{m}}_s = {qs:.2f}\\text{{ kg/s}}$ → มวลค้างบนสายพานเชิงทฤษฎี $\\hat{{m}}_{{\\text{{inf}},s}} = \\dot{{m}}_s (L/v + t_{{\\text{{close}}}}/2) \\approx {qs * 3.5:.1f}\\text{{ kg}}$",
        "- **Conveyor Transport Delay:** ความยาวสายพาน $L = 4.8\\text{ m}$, ความเร็ว $v = 1.6\\text{ m/s}$ ($T_{\\text{belt}} = 3.0\\text{ s}$), เวลาเปิด-ปิดประตูนิวเมติก $t_{\\text{stroke}} = 1.0\\text{ s}$",
        "",
        "## 2. ตารางเปรียบเทียบผลควบคุมการชั่งและความปลอดภัย (Closed-Loop)",
        "",
        "| Experiment | Control Mode | Target (kg) | Final Batch (kg) | Error (kg) | Error (%) | Contam (%) | Fault / Trip Time | Mutex |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for s in summaries:
        ft = f"{s['final_fault']} ({s['fault_trip_t_s']}s)" if s["fault_trip_t_s"] != "" else s["final_fault"]
        md_lines.append(
            f"| {s['experiment']} | {s['control_mode']} | {s['target_kg']} | {s['final_batch_kg']:.1f} | "
            f"{s['error_kg']:+.1f} | {s['error_pct']:+.2f}% | {s['contamination_pct']:.1f}% | {ft} | {'PASS' if s['mutex_ok'] else 'FAIL'} |"
        )
    md_lines += [
        "",
        "## 3. กราฟผลการทดลอง",
        "",
        "![Batch Control Comparison](fig01_batch_control_comparison.png)",
        "",
        "![Safety Interlock Verification](fig02_safety_interlocks.png)",
        "",
    ]
    (RES_DIR / "THESIS_RESULTS_SUMMARY.md").write_text("\n".join(md_lines), encoding="utf-8")

    print("\n=== Experiment Suite Results ===")
    for s in summaries:
        print(
            f"{s['experiment']:30s} | {s['control_mode']:18s} | Final={s['final_batch_kg']:6.1f}kg "
            f"({s['error_pct']:+6.2f}%) | Contam={s['contamination_pct']:4.1f}% | Fault={s['final_fault']} "
            f"{('@ ' + str(s['fault_trip_t_s']) + 's') if s['fault_trip_t_s'] != '' else ''}"
        )
    print(f"\nSaved figures & summary to: {RES_DIR}")


if __name__ == "__main__":
    main()
