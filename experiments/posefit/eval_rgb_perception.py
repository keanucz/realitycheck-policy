"""Evaluate offline RGBPerception on strictly held-out seeds 100-115.

Evaluates on `bolt_and_nut_to_fixture` and `bolt_to_tray` across wrist/left/right cameras:
  1. Fixture mask IoU (learned vs HSV vs hybrid)
  2. Per-part mask IoU, detection recall/precision, part class accuracy, resting-state accuracy
  3. CPU inference latency (ms/frame)
  4. End-to-end pose error (mm / deg) when predicted RGB masks + RGB care masks are fed
     directly into `experiments/posefit/real_fit.fit_part` on the wrist camera, side-by-side
     with the MuJoCo GT-mask baseline.

Usage:
  MUJOCO_GL=egl ~/repos/reality-check-practice/engine/.venv/bin/python \
      experiments/posefit/eval_rgb_perception.py --weights experiments/posefit/weights/rgb_seg_best.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ENGINE_DIR = os.environ.get("RC_ENGINE_DIR") or os.path.expanduser("~/repos/reality-check-practice/engine")
sys.path.insert(0, ENGINE_DIR)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mujoco
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull

import real_fit
from rc_engine.tasks.tabletop import TabletopEnv
from rgb_perception import (
    RGBPerception,
    canonical_part_class,
    detect_fixture_hsv,
    resting_state_from_pose,
)

TASKS = ("bolt_and_nut_to_fixture", "bolt_to_tray")
CAMERAS = ("wrist", "left", "right")
H, W = 360, 640
MIN_GT_PX = 15


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / union if union > 0 else 0.0


def part_pieces_and_meta(env: TabletopEnv, name: str):
    """Build convex mesh pieces for real_fit.fit_part (identical to real_fit.py)."""
    m = env.model
    b = env.part_body[name]
    g = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_dataid[g] >= 0][0]
    V, _ = real_fit.mesh(m, g)
    Rg = np.zeros(9)
    mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
    Vb = V @ Rg.reshape(3, 3).T + m.geom_pos[g]
    part = env._parts[name].part
    if part.shape == "bolt":
        cut = part.under_head_x
        pieces = [Vb[Vb[:, 0] >= cut - 1e-4], Vb[Vb[:, 0] <= cut + 1e-4]]
    else:
        pieces = [Vb]
    pieces = [P[ConvexHull(P).vertices] for P in pieces]
    return pieces, part


def gt_scene_info(env: TabletopEnv):
    """Extract GT fixture mask, GT part instances, and camera params for all 3 cameras."""
    m, d = env.model, env.data
    entries = [(tp.name, tp.part, True) for tp in env.task.parts]
    for name in env.active_clutter:
        entries.append((name, env._parts[name].part, False))

    fix_body = m.body("fixture").id
    body_to_inst = {fix_body: 1}
    gt_parts_meta = []
    for i, (name, part, is_task) in enumerate(entries):
        inst_id = i + 2
        body_to_inst[m.body(f"part_{name}").id] = inst_id
        pos, rot = env.part_pose(name)
        gt_parts_meta.append(
            dict(
                inst_id=inst_id,
                name=name,
                part_id=part.part_id,
                part_class=canonical_part_class(part.part_id),
                shape=part.shape,
                resting_state=resting_state_from_pose(part.shape, rot),
                is_task=is_task,
                pos=pos.copy(),
                rot=rot.copy(),
            )
        )

    def inst_of_body(b: int) -> int:
        while b > 0:
            if b in body_to_inst:
                return body_to_inst[b]
            b = int(m.body_parentid[b])
        return 0

    geom_to_inst = np.array([inst_of_body(int(m.geom_bodyid[g])) for g in range(m.ngeom)] + [0], dtype=np.uint8)
    root = m.body("base_link").id

    def on_robot(b: int) -> bool:
        while b > 0:
            if b == root:
                return True
            b = int(m.body_parentid[b])
        return False

    robot_g = [g for g in range(m.ngeom) if on_robot(int(m.geom_bodyid[g])) and m.geom_group[g] < 3 and m.geom_dataid[g] >= 0]

    r = env._renderer(W, H)
    cams, segs, robot_masks = {}, {}, {}
    f_fn = lambda c: 0.5 * H / math.tan(math.radians(m.cam_fovy[c]) / 2)
    for cn in CAMERAS:
        cid = m.camera(cn).id
        cams[cn] = (d.cam_xmat[cid].reshape(3, 3).copy(), d.cam_xpos[cid].copy(), f_fn(cid))
        r.update_scene(d, camera=cn)
        r.enable_segmentation_rendering()
        try:
            seg = r.render().copy()
        finally:
            r.disable_segmentation_rendering()
        objid = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
        segs[cn] = geom_to_inst[np.where(objid >= 0, objid, m.ngeom)]
        robot_masks[cn] = np.isin(objid, robot_g)

    return gt_parts_meta, cams, segs, robot_masks


def evaluate(
    weights: str,
    seeds: list[int],
    fixture_mode: str = "hsv",
    imgsz: int = 640,
    run_posefit: bool = True,
    out_json: str | None = None,
):
    perc = RGBPerception(weights=weights, device="cpu", imgsz=imgsz, fixture_mode=fixture_mode)
    perc.warmup()

    latencies: list[float] = []
    fix_ious_learned: list[float] = []
    fix_ious_hsv: list[float] = []

    match_rows: list[dict] = []
    total_gt = 0
    total_pred = 0
    total_matched = 0
    pose_rows: list[dict] = []

    for task in TASKS:
        env = TabletopEnv(task)
        for seed in seeds:
            obs = env.reset(seed)
            gt_parts_meta, cams, segs, robot_masks = gt_scene_info(env)

            for cn in CAMERAS:
                rgb = obs.images[cn]
                seg = segs[cn]
                gt_fix = seg == 1

                res = perc.predict(rgb)
                latencies.append(res.latency_ms)

                if gt_fix.sum() >= 50:
                    fix_ious_learned.append(mask_iou(res.fixture_mask, gt_fix))
                    fix_ious_hsv.append(mask_iou(detect_fixture_hsv(rgb), gt_fix))

                # Visible GT parts in this camera
                gt_vis = []
                for gm in gt_parts_meta:
                    gmask = seg == gm["inst_id"]
                    if int(gmask.sum()) >= MIN_GT_PX:
                        gt_vis.append((gm, gmask))

                preds = res.parts
                total_gt += len(gt_vis)
                total_pred += len(preds)

                # Optimal IoU matching via Hungarian algorithm
                matched_gt_to_pred: dict[int, tuple[int, float]] = {}
                if gt_vis and preds:
                    iou_mat = np.zeros((len(gt_vis), len(preds)), dtype=float)
                    for gi, (_, gmask) in enumerate(gt_vis):
                        for pi, pred in enumerate(preds):
                            iou_mat[gi, pi] = mask_iou(gmask, pred.mask)
                    ri, ci = linear_sum_assignment(-iou_mat)
                    for gi, pi in zip(ri, ci):
                        if iou_mat[gi, pi] >= 0.20:
                            matched_gt_to_pred[gi] = (pi, float(iou_mat[gi, pi]))

                for gi, (gm, gmask) in enumerate(gt_vis):
                    if gi in matched_gt_to_pred:
                        pi, miou = matched_gt_to_pred[gi]
                        pred = preds[pi]
                        total_matched += 1
                        match_rows.append(
                            dict(
                                task=task,
                                seed=seed,
                                cam=cn,
                                gt_class=gm["part_class"],
                                pred_class=pred.part_class,
                                gt_state=gm["resting_state"],
                                pred_state=pred.resting_state,
                                is_task=gm["is_task"],
                                iou=miou,
                                filled_iou=mask_iou(real_fit.filled(gmask), real_fit.filled(pred.mask)),
                                class_ok=(gm["part_class"] == pred.part_class),
                                state_ok=(gm["resting_state"] == pred.resting_state),
                                conf=pred.conf,
                            )
                        )
                    else:
                        match_rows.append(
                            dict(
                                task=task,
                                seed=seed,
                                cam=cn,
                                gt_class=gm["part_class"],
                                pred_class=None,
                                gt_state=gm["resting_state"],
                                pred_state=None,
                                is_task=gm["is_task"],
                                iou=0.0,
                                filled_iou=0.0,
                                class_ok=False,
                                state_ok=False,
                                conf=0.0,
                            )
                        )

                # End-to-end real_fit.fit_part evaluation on WRIST camera for lying/flat task parts
                if run_posefit and cn == "wrist":
                    all_part_gt = seg >= 2
                    for gi, (gm, gmask) in enumerate(gt_vis):
                        if not gm["is_task"]:
                            continue
                        is_flat = (gm["resting_state"] == "lying") if gm["shape"] == "bolt" else (gm["resting_state"] == "flat")
                        if not is_flat or int(gmask.sum()) < 80:
                            continue
                        if gi not in matched_gt_to_pred:
                            pose_rows.append(dict(task=task, seed=seed, part=gm["part_id"], shape=gm["shape"], mode="rgb", missed=True))
                            continue

                        pi, miou = matched_gt_to_pred[gi]
                        pred = preds[pi]
                        pieces, part_obj = part_pieces_and_meta(env, gm["name"])
                        pos, rot = gm["pos"], gm["rot"]
                        cam = cams["wrist"]

                        # 1) RGB predicted mask + RGB predicted care mask (zero GT masks!)
                        rgb_obs = real_fit.filled(pred.mask)
                        rgb_care = res.care_mask_for(pi)
                        t0 = time.perf_counter()
                        rx, ry, ryaw, rcost, revals = real_fit.fit_part([rgb_obs], [rgb_care], [cam], pieces, pos[2], rot)
                        rsec = time.perf_counter() - t0

                        # 2) GT mask baseline (same wrist camera, exact segmentation)
                        gt_obs = real_fit.filled(gmask)
                        gt_care = ~((robot_masks["wrist"] | gt_fix | all_part_gt) & (~gmask))
                        t0 = time.perf_counter()
                        gx, gy, gyaw, gcost, geval = real_fit.fit_part([gt_obs], [gt_care], [cam], pieces, pos[2], rot)
                        gsec = time.perf_counter() - t0

                        per = 360.0 if gm["shape"] == "bolt" else (60.0 if gm["shape"] == "nut" else 360.0)
                        for mode, x, y, yaw, cost, sec in (
                            ("rgb", rx, ry, ryaw, rcost, rsec),
                            ("gt", gx, gy, gyaw, gcost, gsec),
                        ):
                            if gm["shape"] == "washer":
                                yaw_deg = 0.0
                                flip = False
                            else:
                                ye = abs((math.degrees(yaw) + per / 2) % per - per / 2)
                                yaw_deg = float(min(ye, 180 - ye) if gm["shape"] == "bolt" else ye)
                                flip = bool(gm["shape"] == "bolt" and ye > 90)
                            pose_rows.append(
                                dict(
                                    task=task,
                                    seed=seed,
                                    part=gm["part_id"],
                                    shape=gm["shape"],
                                    mode=mode,
                                    missed=False,
                                    mask_iou=miou,
                                    pos_mm=float(math.hypot(x - pos[0], y - pos[1]) * 1e3),
                                    yaw_deg=yaw_deg,
                                    flip=flip,
                                    cost=float(cost),
                                    sec=float(sec),
                                )
                            )

    # Aggregate & print summary
    matched = [r for r in match_rows if r["pred_class"] is not None]
    recall = total_matched / total_gt if total_gt else 0.0
    precision = total_matched / total_pred if total_pred else 0.0
    mean_iou = float(np.mean([r["iou"] for r in matched])) if matched else 0.0
    med_iou = float(np.median([r["iou"] for r in matched])) if matched else 0.0
    mean_filled_iou = float(np.mean([r["filled_iou"] for r in matched])) if matched else 0.0
    cls_acc = float(np.mean([r["class_ok"] for r in matched])) if matched else 0.0
    state_acc = float(np.mean([r["state_ok"] for r in matched])) if matched else 0.0
    joint_acc = float(np.mean([r["class_ok"] and r["state_ok"] for r in matched])) if matched else 0.0

    print("\n================ TRACK B: RGB PERCEPTION EVAL (SEEDS 100-115) ================")
    print(f"Weights: {weights}  (size: {Path(weights).stat().st_size / 1e6:.2f} MB)")
    print(f"Frames evaluated: {len(latencies)} ({len(TASKS)} tasks x {len(seeds)} seeds x {len(CAMERAS)} cams)")
    print(f"CPU latency (ms/frame): mean={np.mean(latencies):.1f}  median={np.median(latencies):.1f}  p95={np.percentile(latencies, 95):.1f}")
    print(f"Fixture mask IoU: learned={np.mean(fix_ious_learned):.4f} (med {np.median(fix_ious_learned):.4f})  "
          f"hsv={np.mean(fix_ious_hsv):.4f} (med {np.median(fix_ious_hsv):.4f})")
    print(f"Part detection: GT={total_gt}  Pred={total_pred}  Matched={total_matched}  "
          f"Recall={recall * 100:.1f}%  Precision={precision * 100:.1f}%")
    print(f"Matched part Mask IoU: mean={mean_iou:.4f}  median={med_iou:.4f}  filled_mean={mean_filled_iou:.4f}")
    print(f"Matched part class acc:   {cls_acc * 100:.1f}% ({sum(r['class_ok'] for r in matched)}/{len(matched)})")
    print(f"Matched resting-state acc:{state_acc * 100:.1f}% ({sum(r['state_ok'] for r in matched)}/{len(matched)})")
    print(f"Joint (class+state) acc:  {joint_acc * 100:.1f}% ({sum(r['class_ok'] and r['state_ok'] for r in matched)}/{len(matched)})")

    print("\n--- Per-camera breakdown ---")
    for cn in CAMERAS:
        sub = [r for r in match_rows if r["cam"] == cn]
        msub = [r for r in sub if r["pred_class"] is not None]
        if not msub:
            continue
        print(
            f"  {cn:6s}: recall={len(msub)}/{len(sub)} ({len(msub)/len(sub)*100:5.1f}%)  "
            f"IoU={np.mean([r['iou'] for r in msub]):.3f}  "
            f"cls={np.mean([r['class_ok'] for r in msub])*100:5.1f}%  "
            f"state={np.mean([r['state_ok'] for r in msub])*100:5.1f}%"
        )

    print("\n--- Per-class breakdown (matched) ---")
    for cls in sorted({r["gt_class"] for r in match_rows}):
        sub = [r for r in match_rows if r["gt_class"] == cls]
        msub = [r for r in sub if r["pred_class"] is not None]
        if not msub:
            print(f"  {cls:14s}: recall=0/{len(sub)}")
            continue
        print(
            f"  {cls:14s}: recall={len(msub):3d}/{len(sub):3d} ({len(msub)/len(sub)*100:5.1f}%)  "
            f"IoU={np.mean([r['iou'] for r in msub]):.3f}  "
            f"cls={np.mean([r['class_ok'] for r in msub])*100:5.1f}%  "
            f"state={np.mean([r['state_ok'] for r in msub])*100:5.1f}%"
        )

    if run_posefit and pose_rows:
        print("\n--- End-to-end real_fit.fit_part on WRIST camera (seeds 100-115) ---")
        print(f"{'mode':6s} {'shape':8s}  n  pos_mm med/p90/max    yaw_deg med/p90  flips  mask_iou")
        for mode in ("rgb", "gt"):
            for sh in ("bolt", "nut", "washer", "all"):
                sub = [
                    r for r in pose_rows
                    if r["mode"] == mode and not r["missed"] and (sh == "all" or r["shape"] == sh)
                ]
                if not sub:
                    continue
                pm = np.array([r["pos_mm"] for r in sub])
                yd = np.array([r["yaw_deg"] for r in sub])
                flips = sum(r["flip"] for r in sub)
                mi = np.mean([r["mask_iou"] for r in sub])
                print(
                    f"{mode:6s} {sh:8s} {len(sub):2d}  "
                    f"{np.median(pm):5.2f}/{np.percentile(pm, 90):5.2f}/{pm.max():5.2f}   "
                    f"{np.median(yd):5.2f}/{np.percentile(yd, 90):5.2f}     {flips:2d}    {mi:.3f}"
                )
        missed_n = sum(1 for r in pose_rows if r["mode"] == "rgb" and r["missed"])
        if missed_n:
            print(f"  (RGB missed {missed_n} lying/flat task parts in wrist view)")

    summary = dict(
        weights=str(weights),
        weights_mb=round(Path(weights).stat().st_size / 1e6, 2),
        n_frames=len(latencies),
        latency_ms=dict(
            mean=round(float(np.mean(latencies)), 2),
            median=round(float(np.median(latencies)), 2),
            p95=round(float(np.percentile(latencies, 95)), 2),
        ),
        fixture_iou=dict(
            learned_mean=round(float(np.mean(fix_ious_learned)), 4),
            hsv_mean=round(float(np.mean(fix_ious_hsv)), 4),
        ),
        part_detection=dict(
            gt=total_gt,
            pred=total_pred,
            matched=total_matched,
            recall=round(recall, 4),
            precision=round(precision, 4),
            mean_iou=round(mean_iou, 4),
            median_iou=round(med_iou, 4),
            mean_filled_iou=round(mean_filled_iou, 4),
            class_acc=round(cls_acc, 4),
            state_acc=round(state_acc, 4),
            joint_acc=round(joint_acc, 4),
        ),
        pose_rows=pose_rows,
    )
    if out_json:
        Path(out_json).write_text(json.dumps(summary, indent=2))
        print(f"\nSaved detailed results to {out_json}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(Path(__file__).resolve().parent / "weights" / "rgb_seg_best.pt"))
    ap.add_argument("--seed-start", type=int, default=100)
    ap.add_argument("--seed-end", type=int, default=116, help="Exclusive end seed (default 116 -> seeds 100-115)")
    ap.add_argument("--fixture-mode", default="hsv", choices=["learned", "hsv", "hybrid"])
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--no-posefit", action="store_true")
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()
    evaluate(a.weights, list(range(a.seed_start, a.seed_end)), a.fixture_mode, a.imgsz, not a.no_posefit, a.out_json)


if __name__ == "__main__":
    main()
