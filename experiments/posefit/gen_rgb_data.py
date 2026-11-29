"""Generate YOLO-seg training/validation renders from the contestant pack engine.

Strictly uses seeds >= 1000 for train and seeds >= 2000 for val (seeds 100-199 are
strictly held-out for evaluation). Renders all 3 cameras (wrist, left, right) across
both public tasks plus synthetic coverage tasks so every kit part and resting state
(including nut_m36, nut_m24 on edge, standing/leaning bolts, washer_m33) is covered.

Usage:
  MUJOCO_GL=egl ~/repos/reality-check-practice/engine/.venv/bin/python \
      experiments/posefit/gen_rgb_data.py --out /tmp/rgb_yolo_ds --workers 8
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ENGINE_DIR = os.environ.get("RC_ENGINE_DIR") or os.path.expanduser("~/repos/reality-check-practice/engine")
sys.path.insert(0, ENGINE_DIR)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
from PIL import Image

from rgb_perception import YOLO_CLASSES, YOLO_CLASS_TO_ID, joint_class_name

CAMERAS = ("wrist", "left", "right")
MIN_PX = 15

# Synthetic coverage tasks to ensure all 7 kit parts + all resting states have ample data.
SYNTH_TASKS: dict[str, dict] = {
    "synth_bolts_all": {
        "task_id": "synth_bolts_all",
        "kind": "tabletop",
        "visibility": "public",
        "instructions": ["Synthetic bolt pose coverage."],
        "clutter": [{"part": "washer_m12"}, {"part": "washer_m16"}, {"part": "washer_m20"}],
        "parts": [
            {
                "id": "b16",
                "part": "bolt_m16x50",
                "spawn": {
                    "xy": [0.68, -0.14],
                    "jitter": [0.03, 0.02],
                    "yaw_deg": 0,
                    "yaw_jitter_deg": 180,
                    "pose": {"lying": 2, "leaning": 2, "standing": 3},
                },
            },
            {
                "id": "b24",
                "part": "bolt_m24x70",
                "spawn": {
                    "xy": [0.68, -0.38],
                    "jitter": [0.03, 0.02],
                    "yaw_deg": 0,
                    "yaw_jitter_deg": 180,
                    "pose": {"lying": 2, "leaning": 3, "standing": 3},
                },
            },
            {
                "id": "b30",
                "part": "bolt_m30x100",
                "spawn": {
                    "xy": [0.89, -0.24],
                    "jitter": [0.03, 0.03],
                    "yaw_deg": 0,
                    "yaw_jitter_deg": 180,
                    "pose": {"lying": 2, "leaning": 2, "standing": 2},
                },
            },
        ],
        "goals": [{"part": "b16", "seat": "tray"}],
        "spawn_swap": True,
    },
    "synth_nuts_washer": {
        "task_id": "synth_nuts_washer",
        "kind": "tabletop",
        "visibility": "public",
        "instructions": ["Synthetic nut and washer coverage."],
        "clutter": [{"part": "nut_m12"}, {"part": "nut_m16"}, {"part": "nut_m20"}],
        "parts": [
            {
                "id": "n24",
                "part": "nut_m24",
                "spawn": {
                    "xy": [0.70, -0.15],
                    "jitter": [0.05, 0.03],
                    "yaw_deg": 0,
                    "yaw_jitter_deg": 90,
                    "pose": {"lying": 1, "on_edge": 1},
                },
            },
            {
                "id": "n36",
                "part": "nut_m36",
                "spawn": {
                    "xy": [0.70, -0.34],
                    "jitter": [0.05, 0.03],
                    "yaw_deg": 0,
                    "yaw_jitter_deg": 90,
                    "pose": {"lying": 1, "on_edge": 1},
                },
            },
            {
                "id": "w33",
                "part": "washer_m33",
                "spawn": {
                    "xy": [0.89, -0.09],
                    "jitter": [0.025, 0.03],
                    "yaw_deg": 0,
                    "yaw_jitter_deg": 30,
                },
            },
        ],
        "goals": [{"part": "n36", "seat": "tray"}],
        "spawn_swap": True,
    },
}

_ENVS: dict[str, object] = {}


def _get_env(task_name: str):
    if task_name not in _ENVS:
        from rc_engine.tasks.tabletop import TableTask, TabletopEnv

        if task_name in SYNTH_TASKS:
            t = TableTask.from_json(SYNTH_TASKS[task_name], default_visibility="public")
            _ENVS[task_name] = TabletopEnv(t)
        else:
            _ENVS[task_name] = TabletopEnv(task_name)
    return _ENVS[task_name]


def _largest_polygon(mask_u8: np.ndarray, min_px: int) -> np.ndarray | None:
    if int(mask_u8.sum()) < min_px:
        return None
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea).reshape(-1, 2)
    return c if len(c) >= 3 else None


def _render_job(args: tuple[str, int, str, str]) -> dict:
    task_name, seed, split, out_dir = args
    env = _get_env(task_name)
    obs = env.reset(seed)
    m, d = env.model, env.data
    out = Path(out_dir)

    entries = [(tp.name, tp.part) for tp in env.task.parts]
    for name in env.active_clutter:
        entries.append((name, env._parts[name].part))

    body_to_inst = {m.body("fixture").id: 1}
    inst_cls: dict[int, int] = {1: YOLO_CLASS_TO_ID["fixture"]}
    for i, (name, part) in enumerate(entries):
        inst_id = i + 2
        body_to_inst[m.body(f"part_{name}").id] = inst_id
        _, rot = env.part_pose(name)
        jname = joint_class_name(part.part_id, part.shape, rot)
        inst_cls[inst_id] = YOLO_CLASS_TO_ID[jname]

    def inst_of_body(b: int) -> int:
        while b > 0:
            if b in body_to_inst:
                return body_to_inst[b]
            b = int(m.body_parentid[b])
        return 0

    geom_to_inst = np.array([inst_of_body(int(m.geom_bodyid[g])) for g in range(m.ngeom)] + [0], dtype=np.uint8)

    r = env._renderer(640, 360)
    counts = Counter()
    stem_base = f"{task_name}__{seed:05d}"

    for cam in CAMERAS:
        img = obs.images[cam]
        h, w = img.shape[:2]
        r.update_scene(d, camera=cam)
        r.enable_segmentation_rendering()
        try:
            seg = r.render().copy()
        finally:
            r.disable_segmentation_rendering()
        objid = seg[..., 0]
        inst_mask = geom_to_inst[np.where(objid >= 0, objid, m.ngeom)]

        lines = []
        for inst_id, cid in inst_cls.items():
            poly = _largest_polygon((inst_mask == inst_id).astype(np.uint8), MIN_PX)
            if poly is None:
                continue
            # Half-pixel center offset prevents 0.5 px shift when rasterized back
            xy = ((poly.astype(np.float32) + 0.5) / np.array([w, h], dtype=np.float32)).clip(0.0, 1.0).reshape(-1)
            lines.append(f"{cid} " + " ".join(f"{v:.5f}" for v in xy))
            counts[YOLO_CLASSES[cid]] += 1

        stem = f"{stem_base}__{cam}"
        Image.fromarray(img).save(out / "images" / split / f"{stem}.jpg", quality=92)
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

    return dict(counts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/rgb_yolo_ds")
    ap.add_argument("--n-public", type=int, default=600, help="Train seeds per public task (starting at 1000)")
    ap.add_argument("--n-synth", type=int, default=200, help="Train seeds per synth task (starting at 1000)")
    ap.add_argument("--n-val", type=int, default=50, help="Val seeds per public task (starting at 2000)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    out = Path(a.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, int, str, str]] = []
    # Train: strictly seeds >= 1000
    for task in ("bolt_and_nut_to_fixture", "bolt_to_tray"):
        for s in range(1000, 1000 + a.n_public):
            jobs.append((task, s, "train", str(out)))
    for task in SYNTH_TASKS:
        for s in range(1000, 1000 + a.n_synth):
            jobs.append((task, s, "train", str(out)))
    # Val: strictly seeds >= 2000
    for task in ("bolt_and_nut_to_fixture", "bolt_to_tray"):
        for s in range(2000, 2000 + a.n_val):
            jobs.append((task, s, "val", str(out)))
    for task in SYNTH_TASKS:
        for s in range(2000, 2000 + max(15, a.n_val // 3)):
            jobs.append((task, s, "val", str(out)))

    print(f"Rendering {len(jobs)} seeds ({len(jobs) * 3} frames) with {a.workers} workers -> {out}")
    t0 = time.time()
    total_counts: Counter = Counter()
    with Pool(a.workers) as pool:
        for i, c in enumerate(pool.imap_unordered(_render_job, jobs, chunksize=4), 1):
            total_counts.update(c)
            if i % 100 == 0 or i == len(jobs):
                dt = time.time() - t0
                print(f"  [{i}/{len(jobs)}] {dt:.1f}s ({i / dt:.1f} seeds/s)", flush=True)

    yaml_text = (
        f"path: {out}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(YOLO_CLASSES))
    )
    (out / "data.yaml").write_text(yaml_text)
    print(f"Done in {time.time() - t0:.1f}s. Instance counts:")
    for name in YOLO_CLASSES:
        print(f"  {name:26s}: {total_counts[name]}")


if __name__ == "__main__":
    main()
