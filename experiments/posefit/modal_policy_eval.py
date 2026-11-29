"""100% obs-only Modal evaluation of PoseFitPolicy + zero-rc_engine selftest.

Runs:
  1. `scripts/selftest.py --weights <dir>` in a subprocess WITHOUT `rc_engine` on `sys.path`
     to verify judged-container offline contract compliance (`ALL PASS`).
  2. Closed-loop 100% `obs`-only evaluation of `PoseFitPolicy.act(obs)` across all 6 tasks
     (P1, P2, H1-H4) x 8 seeds (100-107 = 48 episodes) in parallel on Modal GPUs.

Usage:
    modal run experiments/posefit/modal_policy_eval.py
    modal run experiments/posefit/modal_policy_eval.py --n-seeds 8 --weights-subpath track_b_rgb_perception/models/yolo11n-seg_img960_mr4
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RC_ENV_ROOT = Path("/Users/tika/Developer/reality-check-env")

app = modal.App("rc-posefit-policy-eval")
volume = modal.Volume.from_name("rc-workspace", create_if_missing=True)
WORKSPACE_DIR = "/workspace"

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
        "ultralytics>=8.3.0",
        "opencv-python-headless",
        "pillow==13.0.0",
        "scipy",
    )
    .env(
        {
            "MUJOCO_GL": "egl",
            "NVIDIA_DRIVER_CAPABILITIES": "all",
            "YOLO_CONFIG_DIR": "/tmp/ultralytics",
            "MPLCONFIGDIR": "/tmp/matplotlib",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(str(RC_ENV_ROOT / "engine" / "rc_engine"), remote_path="/opt/rc_engine_pkg/rc_engine")
    .add_local_dir(str(RC_ENV_ROOT / "starter" / "rc_sdk" / "rc_sdk"), remote_path="/opt/rc_sdk_pkg/rc_sdk")
    .add_local_dir(
        str(REPO_ROOT),
        remote_path="/opt/repo",
        ignore=[".git", ".venv", "__pycache__", "*.pyc", "experiments/sam3"],
    )
)


@app.function(
    image=image,
    gpu="T4",
    timeout=300,
    volumes={WORKSPACE_DIR: volume},
)
def run_selftest(weights_subpath: str = "track_b_rgb_perception/models/yolo11n-seg_img960_mr4") -> dict[str, Any]:
    """Run scripts/selftest.py in a clean subprocess with ZERO rc_engine on sys.path."""
    weights_dir = f"{WORKSPACE_DIR}/{weights_subpath}"
    env = dict(os.environ)
    env["PYTHONPATH"] = "/opt/rc_sdk_pkg"  # Deliberately EXCLUDES /opt/rc_engine_pkg!
    env["RC_SDK_DIR"] = "/opt/rc_sdk_pkg"
    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "/opt/repo/scripts/selftest.py", "--weights", weights_dir],
        cwd="/opt/repo",
        env=env,
        capture_output=True,
        text=True,
    )
    return {
        "returncode": proc.returncode,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _encode_rgb_jpeg(rgb) -> str:
    import cv2

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _make_schema_v3_obs(
    raw_obs: Any,
    goal_jpegs: dict[str, str],
    episode_id: str,
    step: int,
    task_id: str,
    instruction: str,
) -> dict[str, Any]:
    images = {k: _encode_rgb_jpeg(raw_obs.images[k]) for k in ("wrist", "left", "right")}
    return {
        "schema_version": 3,
        "episode_id": episode_id,
        "step": step,
        "task_id": task_id,
        "instruction": instruction,
        "images": images,
        "goal": goal_jpegs,
        "proprio": {
            "joint_pos": [float(x) for x in raw_obs.joint_pos],
            "joint_vel": [float(x) for x in raw_obs.joint_vel],
            "gripper": float(raw_obs.gripper),
            "ee_pos": [float(x) for x in raw_obs.ee_pos],
            "ee_quat": [float(x) for x in raw_obs.ee_quat],
        },
    }


@app.function(
    image=image,
    gpu="T4",
    timeout=900,
    volumes={WORKSPACE_DIR: volume},
)
def eval_task_seeds(
    task_label: str,
    task_source: str,
    seeds: list[int],
    weights_subpath: str = "track_b_rgb_perception/models/yolo11n-seg_img960_mr4",
    max_steps: int = 1200,
    enforce_safety: bool = False,
) -> list[dict[str, Any]]:
    """Run closed-loop episodes for one task across `seeds`, feeding ONLY schema v3 `obs` to `PoseFitPolicy`."""
    sys.path.insert(0, "/opt/rc_sdk_pkg")
    sys.path.insert(0, "/opt/rc_engine_pkg")
    sys.path.insert(0, "/opt/repo")

    if enforce_safety:
        os.environ["RC_SAFETY_STOP"] = "enforce"
    os.environ["RC_WEIGHTS_DIR"] = f"{WORKSPACE_DIR}/{weights_subpath}"

    from rc_engine.schema import JointDelta
    from rc_engine.tasks.tabletop import TabletopEnv, load_task_file
    from policy.posefit_policy import PoseFitPolicy

    if task_source.endswith(".json"):
        task = load_task_file(Path("/opt/repo") / task_source, default_visibility="hidden")
    else:
        task = task_source
    env = TabletopEnv(task)
    env.render = True

    policy = PoseFitPolicy()
    t_load0 = time.monotonic()
    policy.load()
    load_sec = time.monotonic() - t_load0

    results: list[dict[str, Any]] = []
    for seed in seeds:
        env.render = True
        raw_obs = env.reset(seed)
        instruction = env.episode.instruction if env.episode is not None else env.task.instruction
        task_id = env.task.task_id
        episode_id = f"{task_label}-s{seed}"
        goal_jpegs = {k: _encode_rgb_jpeg(raw_obs.images[k]) for k in ("wrist", "left", "right")}

        step = 0
        act_calls = 0
        act_wall_sec = 0.0
        res = None
        t_ep0 = time.monotonic()

        while step < max_steps:
            obs_dict = _make_schema_v3_obs(raw_obs, goal_jpegs, episode_id, step, task_id, instruction)
            t0 = time.monotonic()
            action = policy.act(obs_dict)
            act_wall_sec += time.monotonic() - t0
            act_calls += 1

            if action.get("type") == "action_chunk":
                actions = action["actions"]
            else:
                actions = [action]

            for idx, item in enumerate(actions):
                env.render = (idx == len(actions) - 1) or (step + 1 >= max_steps)
                jd = JointDelta(values=tuple(float(v) for v in item["values"]), gripper=float(item["gripper"]))
                res = env.step(jd)
                raw_obs = res.obs
                step += 1
                if res.done or step >= max_steps:
                    break
            if res is not None and res.done:
                break

        ev = env.evaluate()
        discovered = (
            [(k, tp.part.part_id) for k, tp in policy._env._parts.items()]
            if policy._env is not None
            else []
        )
        stage = policy._ctrl.stage if policy._ctrl is not None else policy._phase
        routed = [(g.part_id, g.target_seat) for g in policy._ctrl.detailed_goals] if policy._ctrl is not None else []
        retries = policy._ctrl.retries if policy._ctrl is not None else 0
        ep_wall = time.monotonic() - t_ep0

        print(
            f"[eval] {task_label} s{seed}: succ={bool(res.success) if res else False} "
            f"score={float(res.score) if res else 0:.1f} steps={step} act={act_wall_sec:.2f}s "
            f"wall={ep_wall:.1f}s stage={stage} disc={discovered} routed={routed}",
            flush=True,
        )
        results.append({
            "task": task_label,
            "seed": seed,
            "success": bool(res.success) if res is not None else False,
            "score": float(res.score) if res is not None else 0.0,
            "steps": step,
            "act_calls": act_calls,
            "act_wall_sec": round(act_wall_sec, 3),
            "load_sec": round(load_sec, 2),
            "stage": stage,
            "retries": retries,
            "goals_met": [bool(gs.met) for gs in ev.goals],
            "decoys_clear": bool(ev.decoys_clear),
            "protective_stop": env.protective_stop,
            "peak_tcp_force": round(float(env.safety_peaks.get("tcp_force_n", 0.0)), 1),
            "discovered": discovered,
            "routed": routed,
            "instruction": instruction,
        })
    return results


@app.local_entrypoint()
def main(
    n_seeds: int = 8,
    weights_subpath: str = "track_b_rgb_perception/models/yolo11n-seg_img960_mr4",
    skip_selftest: bool = False,
) -> None:
    import numpy as np

    if not skip_selftest:
        print("=== [1/2] Running scripts/selftest.py (ZERO rc_engine on sys.path) ===", flush=True)
        st = run_selftest.remote(weights_subpath=weights_subpath)
        print(st["stdout"], end="")
        if st["stderr"]:
            print("STDERR:\n" + st["stderr"], end="")
        print(f"selftest returncode={st['returncode']} ({st['elapsed_s']}s)\n", flush=True)
        if st["returncode"] != 0 or "ALL PASS" not in st["stdout"]:
            raise SystemExit("selftest did not finish with ALL PASS!")

    tasks = [
        ("P1", "bolt_to_tray"),
        ("P2", "bolt_and_nut_to_fixture"),
        ("H1", "experiments/posefit/hidden_proxies/h1_washer_bolt_stack.json"),
        ("H2", "experiments/posefit/hidden_proxies/h2_washer_on_bolt.json"),
        ("H3", "experiments/posefit/hidden_proxies/h3_stand_bolt_tray.json"),
        ("H4", "experiments/posefit/hidden_proxies/h1_m24_and_m36.json"),
    ]
    seeds = ([100 + s for s in range(min(12, n_seeds))] + [200 + s for s in range(max(0, n_seeds - 12))])[:n_seeds]
    shards = 4 if n_seeds >= 16 else (2 if n_seeds >= 8 else 1)
    chunk = max(1, (len(seeds) + shards - 1) // shards)
    jobs = [
        (label, src, seeds[i : i + chunk], weights_subpath, 1200, False)
        for label, src in tasks
        for i in range(0, len(seeds), chunk)
    ]
    print(f"=== [2/2] Running {len(tasks) * len(seeds)} 100% obs-only closed-loop episodes across {len(jobs)} Modal GPUs ===", flush=True)
    t0 = time.monotonic()
    rows = [r for batch in eval_task_seeds.starmap(jobs) for r in batch]
    wall = time.monotonic() - t0
    Path("/tmp/modal_policy_eval_results.json").write_text(json.dumps(rows, indent=2))

    print(
        f"\n{'Task':<6} {'Pass':>7} {'MeanScore':>10} {'MeanSteps':>10} {'ActSec(med/max)':>16} "
        f"{'PStops':>7} {'MaxF(N)':>8}"
    )
    task_means: dict[str, float] = {}
    for label, _ in tasks:
        sub = [r for r in rows if r["task"] == label]
        succ = sum(r["success"] for r in sub)
        mscore = float(np.mean([r["score"] for r in sub]))
        msteps = float(np.mean([r["steps"] for r in sub]))
        act_med = float(np.median([r["act_wall_sec"] for r in sub]))
        act_max = float(np.max([r["act_wall_sec"] for r in sub]))
        pstops = sum(1 for r in sub if r["protective_stop"] is not None)
        maxf = max(r["peak_tcp_force"] for r in sub)
        task_means[label] = mscore
        print(
            f"{label:<6} {succ:>3d}/{len(sub):<3d} {mscore:>10.2f} {msteps:>10.1f} "
            f"{act_med:>6.2f}s / {act_max:<6.2f}s {pstops:>7d} {maxf:>8.1f}"
        )

    weighted = (
        task_means["P1"] + task_means["P2"]
        + 1.5 * (task_means["H1"] + task_means["H2"] + task_means["H3"] + task_means["H4"])
    ) / 8.0
    total_succ = sum(r["success"] for r in rows)
    total_pstops = sum(1 for r in rows if r["protective_stop"] is not None)
    print(
        f"\nOVERALL: {total_succ}/{len(rows)} passed | Weighted 6-task score = {weighted:.2f} | "
        f"Protective stops = {total_pstops} | Eval wall = {wall:.1f}s"
    )

    failures = [r for r in rows if not r["success"]]
    if failures:
        print(f"\n--- Failure diagnostics ({len(failures)} episodes) ---")
        for r in failures[:20]:
            print(
                f"  {r['task']} s{r['seed']}: score={r['score']:.1f} steps={r['steps']} stage={r['stage']} "
                f"goals={r['goals_met']} pstop={r['protective_stop']} disc={r['discovered']} routed={r['routed']}"
            )
