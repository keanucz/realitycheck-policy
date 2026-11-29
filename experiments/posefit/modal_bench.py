"""Fast 24-worker parallel Modal benchmark for PoseFit GeneralController + TaskRouter.

Runs 24 diverse seeds x 6 tasks = 144 episodes under BOTH exact poses and 2mm/1deg noise
(288 episodes total) in < 60s using 24 parallel Modal CPU workers.

Usage:
  /Users/tika/Library/Python/3.10/bin/modal run experiments/posefit/modal_bench.py
  /Users/tika/Library/Python/3.10/bin/modal run experiments/posefit/modal_bench.py --tasks H1,H3
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import modal

POSEFIT_DIR = Path(__file__).resolve().parent
RC_ENV_ROOT = Path("/Users/tika/Developer/reality-check-env")

SEEDS: list[int] = list(range(100, 112)) + list(range(200, 212))  # 24 diverse seeds

TASKS: list[tuple[str, str]] = [
    ("P1", "bolt_to_tray"),
    ("P2", "bolt_and_nut_to_fixture"),
    ("H1", "/opt/posefit/hidden_proxies/h1_washer_bolt_stack.json"),
    ("H2", "/opt/posefit/hidden_proxies/h2_washer_on_bolt.json"),
    ("H3", "/opt/posefit/hidden_proxies/h3_stand_bolt_tray.json"),
    ("H4", "/opt/posefit/hidden_proxies/h1_m24_and_m36.json"),
]

CONDITIONS: list[tuple[str, float, float]] = [
    ("exact", 0.0, 0.0),
    ("noise_2mm_1deg", 2.0, 1.0),
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "libegl1",
        "libgl1",
        "libglx-mesa0",
        "libgl1-mesa-dri",
        "libglib2.0-0",
        "libgomp1",
    )
    .uv_pip_install(
        "mujoco==4.0.1",
        "scipy",
        "pillow==13.0.0",
    )
    .env(
        {
            "MUJOCO_GL": "egl",
            "PYTHONPATH": "/opt/rc:/opt/posefit:/root",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(str(RC_ENV_ROOT / "engine" / "rc_engine"), remote_path="/opt/rc/rc_engine")
    .add_local_dir(str(RC_ENV_ROOT / "starter" / "rc_sdk" / "rc_sdk"), remote_path="/opt/rc/rc_sdk")
    .add_local_dir(str(POSEFIT_DIR), remote_path="/opt/posefit")
)

app = modal.App("rc-posefit-bench", image=image)


def _describe_part_states(env: Any) -> dict[str, dict[str, Any]]:
    states: dict[str, dict[str, Any]] = {}
    for tp in env.task.parts:
        name = tp.name
        part = tp.part
        pos, rot = env.part_pose(name)
        pose = "lying"
        if part.shape == "bolt":
            tilt = float(rot[2, 0])
            if abs(tilt) > 0.92:
                pose = "standing_head_down" if tilt < 0 else "standing_head_up"
            elif abs(tilt) > 0.30:
                pose = "leaning"
        elif part.shape == "nut":
            if abs(float(rot[2, 2])) < 0.50:
                pose = "on_edge"
        states[name] = {
            "part_type": part.part_id,
            "pose": pose,
            "xy": [round(float(pos[0]), 4), round(float(pos[1]), 4)],
            "z": round(float(pos[2]), 4),
        }
    return states


def _describe_goal_measures(env: Any) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    ev = env.evaluate()
    for i, goal in enumerate(env.task.goals):
        gs = ev.goals[i]
        q, limit = env.goal_quality(goal)
        measures = env.goal_measures(goal)
        m_list = None
        if measures is not None:
            m_list = [
                {
                    "label": m.label,
                    "err": round(float(m.err), 5),
                    "tol": round(float(m.tol), 5),
                    "ok": bool(m.err <= m.tol),
                }
                for m in measures
            ]
        details.append(
            {
                "part": goal.part,
                "seat": goal.seat,
                "on": getattr(goal, "on", None),
                "pose": getattr(goal, "pose", None),
                "met": bool(gs.met),
                "quality": round(float(q), 3),
                "limit": limit,
                "measures": m_list,
            }
        )
    return details


@app.function(cpu=2.0, memory=4096, timeout=600)
def run_seed_batch(
    seed: int,
    tasks: list[tuple[str, str]],
    conditions: list[tuple[str, float, float]],
    max_steps: int = 1200,
) -> list[dict[str, Any]]:
    import sys

    if "/opt/posefit" not in sys.path:
        sys.path.insert(0, "/opt/posefit")
    if "/opt/rc" not in sys.path:
        sys.path.insert(0, "/opt/rc")

    import general_controller as gc
    from rc_engine.schema import JointDelta

    rows: list[dict[str, Any]] = []
    for label, source in tasks:
        env = gc._get_env(source)  # cached per container
        for cond_name, mm, deg in conditions:
            env.reset(seed)
            part_start_states = _describe_part_states(env)
            instruction = env.episode.instruction if getattr(env, "episode", None) is not None else env.task.instruction

            true_pose = env.part_pose
            noisy_pose = gc._make_noisy_pose(true_pose, seed, mm, deg) if (mm > 0.0 or deg > 0.0) else true_pose

            env.part_pose = noisy_pose
            try:
                ctl = gc.GeneralController(env)
            finally:
                env.part_pose = true_pose

            res = None
            t = 0
            for t in range(max_steps):
                env.part_pose = noisy_pose
                try:
                    dq, g = ctl.act()
                finally:
                    env.part_pose = true_pose
                res = env.step(JointDelta(values=tuple(float(v) for v in dq), gripper=float(g)))
                if res.done:
                    break

            ev = env.evaluate()
            goal_details = _describe_goal_measures(env)
            routed = [
                {"part_id": g.part_id, "target_seat": g.target_seat, "pose": g.pose, "on": g.on}
                for g in ctl.detailed_goals
            ]
            rows.append(
                {
                    "task": label,
                    "cond": cond_name,
                    "seed": seed,
                    "mm": mm,
                    "deg": deg,
                    "success": bool(res.success),
                    "score": float(res.score),
                    "quality": round(float(getattr(env, "hold_quality", 0.0) if res.success else ev.quality), 3),
                    "steps": t + 1,
                    "stage": ctl.stage,
                    "retries": ctl.retries,
                    "failures": list(ctl.failures),
                    "goals": [bool(gs.met) for gs in ev.goals],
                    "decoys_clear": bool(ev.decoys_clear),
                    "peak_flange_speed": round(ctl.arm.peak_flange_speed, 3),
                    "safety_peaks": {k: round(float(v), 2) for k, v in env.safety_peaks.items()},
                    "protective_stop": env.protective_stop,
                    "part_start_states": part_start_states,
                    "goal_measures_detail": goal_details,
                    "routed_goals": routed,
                    "instruction": instruction,
                }
            )
    return rows


def run_router_unit_tests() -> bool:
    """Verify task_router.route_task_detailed on paraphrased instructions & decoy side notes."""
    import sys

    if str(POSEFIT_DIR) not in sys.path:
        sys.path.insert(0, str(POSEFIT_DIR))
    from task_router import route_task_detailed

    seats = {
        "tray": {"kind": "tray", "xy": (0.75, 0.15)},
        "bore_m16": {"kind": "hole_vertical", "xy": (0.75, -0.02), "diameter": 0.0175, "intended_part": "bolt_m16x50"},
        "bore_m24": {"kind": "hole_vertical", "xy": (0.75, -0.08), "diameter": 0.0255, "intended_part": "bolt_m24x70"},
        "bore_m30": {"kind": "hole_vertical", "xy": (0.75, -0.14), "diameter": 0.0315, "intended_part": "bolt_m30x100"},
        "hex_m24": {"kind": "hex_pocket", "xy": (0.82, -0.02), "across_flats": 0.037, "intended_part": "nut_m24"},
        "hex_m30": {"kind": "hex_pocket", "xy": (0.82, -0.08), "across_flats": 0.047, "intended_part": "nut_m30"},
        "hex_m36": {"kind": "hex_pocket", "xy": (0.82, -0.14), "across_flats": 0.056, "intended_part": "nut_m36"},
    }

    parts_h1 = [
        {"id": "washer", "part_type": "washer_m33", "shape": "washer", "xy": (0.85, -0.14), "outer_diameter_m": 0.060},
        {"id": "bolt", "part_type": "bolt_m30x100", "shape": "bolt", "xy": (0.64, -0.22), "diameter_m": 0.030, "length_m": 0.100},
        {"id": "clutter_0", "part_type": "nut_m12", "shape": "nut", "xy": (0.60, -0.30), "across_flats_m": 0.018},
    ]
    parts_h2 = [
        {"id": "bolt", "part_type": "bolt_m30x100", "shape": "bolt", "xy": (0.64, -0.20), "diameter_m": 0.030, "length_m": 0.100, "pose": "standing"},
        {"id": "washer", "part_type": "washer_m33", "shape": "washer", "xy": (0.86, -0.15), "outer_diameter_m": 0.060},
    ]
    parts_h3 = [
        {"id": "bolt", "part_type": "bolt_m30x100", "shape": "bolt", "xy": (0.68, -0.22), "diameter_m": 0.030, "length_m": 0.100},
    ]
    parts_h4 = [
        {"id": "target_bolt", "part_type": "bolt_m24x70", "shape": "bolt", "xy": (0.68, -0.15), "diameter_m": 0.024, "length_m": 0.070},
        {"id": "decoy_bolt", "part_type": "bolt_m16x50", "shape": "bolt", "xy": (0.68, -0.34), "diameter_m": 0.016, "length_m": 0.050},
        {"id": "target_nut", "part_type": "nut_m36", "shape": "nut", "xy": (0.88, -0.10), "across_flats_m": 0.055},
        {"id": "clutter_0", "part_type": "washer_m12", "shape": "washer", "xy": (0.60, -0.30), "outer_diameter_m": 0.024},
    ]

    cases = [
        (
            "H1 spacer + screw paraphrase",
            "Place the spacer over the M30 hole, then insert the screw through it.",
            parts_h1,
            [("washer", "bore_m30", None, None), ("bolt", "bore_m30", None, "washer")],
        ),
        (
            "H2 encircle standing bolt",
            "Encircle the standing bolt with the washer without knocking it over.",
            parts_h2,
            [("washer", "", None, "bolt")],
        ),
        (
            "H2 drop spacer onto upright bolt",
            "Drop the spacer onto the upright bolt's shank without moving the bolt.",
            parts_h2,
            [("washer", "", None, "bolt")],
        ),
        (
            "H3 upside down in bin",
            "Set the bolt upside down in the bin.",
            parts_h3,
            [("bolt", "tray", "standing", None)],
        ),
        (
            "H4 24-millimetre + decoy side note",
            "Insert the 24-millimetre bolt into its bore and seat the M36 nut in its hex pocket. Do not touch the M16 bolt; leave all other parts alone.",
            parts_h4,
            [("target_bolt", "bore_m24", None, None), ("target_nut", "hex_m36", None, None)],
        ),
        (
            "H4 decoy prohibition before goal",
            "Leave all other parts alone. Do not touch the M16 bolt. Put the larger bolt in its matching hole and the nut in its hex recess.",
            parts_h4,
            [("target_bolt", "bore_m24", None, None), ("target_nut", "hex_m36", None, None)],
        ),
        (
            "H1 standing M24 bolt through washer",
            "Place the washer flat over the M24 bore, then insert the standing M24 bolt through it.",
            [
                {"id": "washer", "part_type": "washer_m33", "shape": "washer", "xy": (0.85, -0.14), "outer_diameter_m": 0.060},
                {"id": "bolt_m24", "part_type": "bolt_m24x70", "shape": "bolt", "xy": (0.64, -0.22), "diameter_m": 0.024, "length_m": 0.070, "pose": "standing"},
                {"id": "bolt_m16", "part_type": "bolt_m16x50", "shape": "bolt", "xy": (0.64, -0.34), "diameter_m": 0.016, "length_m": 0.050},
            ],
            [("washer", "bore_m24", None, None), ("bolt_m24", "bore_m24", None, "washer")],
        ),
        (
            "H4 36-millimetre nut + leave untouched",
            "Seat the 36-millimetre hex nut in its hex recess and put the 24-millimetre screw in its bore. Leave all other parts untouched.",
            parts_h4,
            [("target_nut", "hex_m36", None, None), ("target_bolt", "bore_m24", None, None)],
        ),
    ]

    all_ok = True
    for name, instr, parts, expected in cases:
        got = route_task_detailed(instr, None, parts, seats)
        got_tuples = [(g.part_id, g.target_seat, g.pose, g.on) for g in got]
        if got_tuples != expected:
            print(f"  [ROUTER FAIL] {name}: got={got_tuples}, expected={expected}")
            all_ok = False
    if all_ok:
        print(f"[ROUTER PASS] All {len(cases)}/{len(cases)} paraphrased/decoy router tests passed.")
    return all_ok


@app.local_entrypoint()
def main(
    tasks: str = "",
    conds: str = "",
    n_seeds: int = 24,
    out: str = "/tmp/modal_bench_results.json",
    show_failures: int = 30,
) -> None:
    t0 = time.time()
    run_router_unit_tests()

    sel_tasks = TASKS
    if tasks:
        wanted = {x.strip().upper() for x in tasks.split(",") if x.strip()}
        sel_tasks = [t for t in TASKS if t[0] in wanted]

    sel_conds = CONDITIONS
    if conds:
        wanted_c = {x.strip().lower() for x in conds.split(",") if x.strip()}
        sel_conds = [c for c in CONDITIONS if c[0].lower() in wanted_c]

    sel_seeds = SEEDS[:n_seeds]
    print(
        f"\nLaunching {len(sel_seeds)} parallel Modal workers "
        f"({len(sel_seeds)} seeds x {len(sel_tasks)} tasks x {len(sel_conds)} conds = "
        f"{len(sel_seeds) * len(sel_tasks) * len(sel_conds)} episodes)..."
    )

    all_rows: list[dict[str, Any]] = []
    for batch in run_seed_batch.map(
        sel_seeds,
        kwargs={"tasks": sel_tasks, "conditions": sel_conds},
    ):
        all_rows.extend(batch)

    elapsed = time.time() - t0
    print(f"Completed {len(all_rows)} episodes in {elapsed:.1f}s.")

    summary: dict[str, Any] = {}
    for cond_name, mm, deg in sel_conds:
        print(f"\n=== {cond_name} (mm={mm}, deg={deg}, {len(sel_seeds)} seeds/task) ===")
        print(
            f"{'Task':<6} {'Pass':>7} {'MeanScore':>10} {'MeanQ':>7} {'MeanSteps':>10} "
            f"{'Retries':>8} {'PStops':>7} {'MaxFlange':>10} {'MaxF(N)':>9}"
        )
        task_means: dict[str, float] = {}
        cond_rows = [r for r in all_rows if r["cond"] == cond_name]
        for label, _ in sel_tasks:
            sub = [r for r in cond_rows if r["task"] == label]
            if not sub:
                continue
            succ = sum(1 for r in sub if r["success"])
            mscore = sum(r["score"] for r in sub) / len(sub)
            mq = sum(r["quality"] for r in sub) / len(sub)
            msteps = sum(r["steps"] for r in sub) / len(sub)
            retries = sum(r["retries"] for r in sub)
            pstops = sum(1 for r in sub if r["protective_stop"] is not None)
            mflange = max(r["peak_flange_speed"] for r in sub)
            mforce = max(r["safety_peaks"].get("tcp_force_n", 0.0) for r in sub)
            task_means[label] = mscore
            print(
                f"{label:<6} {succ:>3d}/{len(sub):<3d} {mscore:>10.2f} {mq:>7.3f} {msteps:>10.1f} "
                f"{retries:>8d} {pstops:>7d} {mflange:>10.3f} {mforce:>9.1f}"
            )
        if all(k in task_means for k in ("P1", "P2", "H1", "H2", "H3", "H4")):
            weighted = (
                task_means["P1"]
                + task_means["P2"]
                + 1.5 * (task_means["H1"] + task_means["H2"] + task_means["H3"] + task_means["H4"])
            ) / 8.0
            print(f"Weighted 6-task score (P1+P2+1.5*(H1..H4))/8 = {weighted:.2f}")
            summary[cond_name] = {"task_means": task_means, "weighted": weighted}
        else:
            summary[cond_name] = {"task_means": task_means}

        # Print failure diagnostics
        fails = [r for r in cond_rows if not r["success"]]
        print(f"Failures ({cond_name}): {len(fails)}/{len(cond_rows)}")
        for r in fails[:show_failures]:
            starts = {k: v["pose"] for k, v in r["part_start_states"].items()}
            g_str = []
            for gd in r["goal_measures_detail"]:
                if gd["met"]:
                    g_str.append(f"{gd['part']}:OK(q={gd['quality']})")
                else:
                    bad = [
                        f"{m['label']}={m['err']}/{m['tol']}"
                        for m in (gd["measures"] or [])
                        if not m["ok"]
                    ]
                    g_str.append(f"{gd['part']}:FAIL({','.join(bad) if bad else 'untoleranced'})")
            print(
                f"  {r['task']} s={r['seed']:3d} score={r['score']:5.1f} steps={r['steps']:4d} "
                f"stage={r['stage']:<20s} fails={r['failures'][:3]} pstop={r['protective_stop']} "
                f"starts={starts} goals=[{'; '.join(g_str)}]"
            )

    Path(out).write_text(json.dumps({"summary": summary, "rows": all_rows}, indent=2))
    print(f"\nSaved full results to {out}")
