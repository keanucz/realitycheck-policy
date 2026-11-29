"""Visual run-inspection harness: run episodes, record annotated 3-view MP4 + perception diagnostics.

Supports both public benchmark tasks:
  bolt_to_tray             (P1: M30x100 bolt on even seeds, M33 washer on odd seeds -> tray)
  bolt_and_nut_to_fixture  (P2: M16x50 bolt -> bore_m16, M30 nut -> hex_m30)

Modes:
  true                Privileged ground-truth poses fed to the scripted expert
  fitted_wrist_right  Initial pose fitted via real_fit (wrist if visible, else true right camera)
  fitted_nominal      Initial pose fitted via real_fit on uncorrected nominal left+right cameras
  noisy_5mm           True poses + 5 mm / 2 deg constant bias
  noisy_10mm          True poses + 10 mm / 4 deg constant bias

Usage:
  python record.py --task bolt_to_tray --mode fitted_wrist_right --seeds 100 101
  python record.py --task bolt_and_nut_to_fixture --mode fitted_wrist_right --seeds 101 102
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

try:
    import torch  # Import before MuJoCo EGL initializes Mesa LLVM
    from ultralytics import YOLO as _YOLO  # noqa: F401
except Exception:
    pass

os.environ.setdefault("MUJOCO_GL", "egl")
HERE = Path(__file__).resolve().parent
POSEFIT = HERE.parent
REPO = POSEFIT.parent.parent
sys.path.insert(0, str(POSEFIT))
sys.path.insert(0, str(REPO / "experiments" / "es"))
sys.path.insert(0, os.environ.get("RC_ENGINE_DIR") or os.path.expanduser("~/repos/reality-check-practice/engine"))

import cv2
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

import real_fit as rf
import wrist_survey as ws
from controller import INIT as TRAY_INIT, ScriptedController
from fixture_expert import INIT as FIX_INIT, FixtureExpert
from general_controller import GeneralController
from rc_engine.schema import JointDelta
from rc_engine.tasks.tabletop import TabletopEnv, load_task_file

W, H = 640, 360
TILE_W, TILE_H = 480, 270
HUD_H = 56
RUNS_DIR = POSEFIT / "runs"
PROXIES_DIR = POSEFIT / "hidden_proxies"

TASK_META = {
    "bolt_to_tray": {
        "code": "P1",
        "title": "Part to Tray",
        "weight_pct": 12.5,
        "seats": ("tray",),
        "spec": "bolt_to_tray",
    },
    "bolt_and_nut_to_fixture": {
        "code": "P2",
        "title": "Bolt & Nut to Fixture",
        "weight_pct": 12.5,
        "seats": ("bore_m16", "hex_m30"),
        "spec": "bolt_and_nut_to_fixture",
    },
    "h1_washer_bolt_stack": {
        "code": "H1",
        "title": "H1: Washer-then-Bolt Stack (bore_m30)",
        "weight_pct": 18.75,
        "seats": ("bore_m30",),
        "spec": str(PROXIES_DIR / "h1_washer_bolt_stack.json"),
    },
    "h2_washer_on_bolt": {
        "code": "H2",
        "title": "H2: Ring Toss (Washer onto Standing Bolt)",
        "weight_pct": 18.75,
        "seats": (),
        "spec": str(PROXIES_DIR / "h2_washer_on_bolt.json"),
    },
    "h3_stand_bolt_tray": {
        "code": "H3",
        "title": "H3: Stand Bolt Upright in Tray",
        "weight_pct": 18.75,
        "seats": ("tray",),
        "spec": str(PROXIES_DIR / "h3_stand_bolt_tray.json"),
    },
    "h1_m24_and_m36": {
        "code": "H4",
        "title": "H4: Unused Kit (M24 Bolt + M36 Nut + Decoys)",
        "weight_pct": 18.75,
        "seats": ("bore_m24", "hex_m36"),
        "spec": str(PROXIES_DIR / "h1_m24_and_m36.json"),
    },
}

MODE_SHORTCUTS = {
    "true": ["true part poses", "true fixture seats", "privileged expert"],
    "fitted_wrist_right": ["MuJoCo seg masks", "true right-cam pose (nut)", "true fixture seats", "non-flat true fallback"],
    "fitted_nominal": ["MuJoCo seg masks", "true fixture seats", "non-flat true fallback"],
    "wrist_survey": ["MuJoCo seg masks (Track B pending)"],
    "offline_rgb": [],
    "noisy_5mm": ["true poses + 5mm noise", "true fixture seats"],
    "noisy_10mm": ["true poses + 10mm noise", "true fixture seats"],
}


def _cam_params(m, d, name: str, nominal: bool = False, env=None):
    c = m.camera(name).id
    f = 0.5 * H / math.tan(math.radians(m.cam_fovy[c]) / 2)
    if nominal and name != "wrist" and env is not None:
        Rn = np.zeros(9)
        mujoco.mju_quat2Mat(Rn, env._camera_base[1][c])  # noqa: SLF001
        return Rn.reshape(3, 3), env._camera_base[0][c].copy(), f  # noqa: SLF001
    return d.cam_xmat[c].reshape(3, 3).copy(), d.cam_xpos[c].copy(), f


def _project_xy(pts3d: np.ndarray, cam) -> np.ndarray:
    uv = rf.project(pts3d, cam)
    return uv * np.array([TILE_W / W, TILE_H / H])


def _part_pieces(env, name: str):
    m = env.model
    b = env.part_body[name]
    g = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_dataid[g] >= 0][0]
    V, _ = rf.mesh(m, g)
    Rg = np.zeros(9)
    mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
    Vb = V @ Rg.reshape(3, 3).T + m.geom_pos[g]
    shape = env._parts[name].part.shape  # noqa: SLF001
    if shape == "bolt":
        cut = env._parts[name].part.under_head_x  # noqa: SLF001
        pieces = [Vb[Vb[:, 0] >= cut - 1e-4], Vb[Vb[:, 0] <= cut + 1e-4]]
    else:
        pieces = [Vb]
    return [P[ConvexHull(P).vertices] for P in pieces]


def _draw_outline(img, pieces, pos, rot, cam, color, thickness=1):
    for P in pieces:
        Pw = P @ rot.T + pos
        uv = _project_xy(Pw, cam)
        if np.any(np.isnan(uv)):
            continue
        hull = cv2.convexHull(np.round(uv).astype(np.int32))
        cv2.polylines(img, [hull], True, color, thickness, cv2.LINE_AA)
    c_uv = _project_xy(pos[None, :], cam)[0]
    tip_uv = _project_xy((pos + rot[:, 0] * 0.03)[None, :], cam)[0]
    if 0 <= c_uv[0] < TILE_W and 0 <= c_uv[1] < TILE_H:
        cv2.arrowedLine(
            img,
            (int(round(c_uv[0])), int(round(c_uv[1]))),
            (int(round(tip_uv[0])), int(round(tip_uv[1]))),
            color,
            thickness,
            cv2.LINE_AA,
            tipLength=0.35,
        )


def _draw_seats(img, env, cam, seat_names):
    for name in seat_names:
        if name not in env.seats:
            continue
        st = env.seats[name]
        z = getattr(st, "top_z", None) or getattr(st, "floor_z", 0.02)
        p = np.array([[st.xy[0], st.xy[1], z]], dtype=float)
        uv = _project_xy(p, cam)[0]
        x, y = int(round(uv[0])), int(round(uv[1]))
        if 4 <= x < TILE_W - 4 and 4 <= y < TILE_H - 4:
            cv2.drawMarker(img, (x, y), (0, 230, 255), cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)
            cv2.putText(img, name.split("_")[0], (x + 6, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 230, 255), 1, cv2.LINE_AA)


def _resting_state(shape: str, rot: np.ndarray) -> str:
    if shape == "bolt":
        z = abs(rot[2, 0])
        if z < 0.3:
            return "lying"
        return "standing" if z > 0.9 else "leaning"
    return "flat" if abs(rot[2, 2]) > 0.9 else "edge"


def _estimate_initial_poses(env, target_parts: list[str], mode: str, seed: int, out_dir: Path):
    m, d = env.model, env.data
    rng = np.random.default_rng(seed * 97 + 13)
    bias = {}
    diags = []

    if mode == "true":
        for name in target_parts:
            pos, rot = env.part_pose(name)
            shape = env._parts[name].part.shape  # noqa: SLF001
            bias[name] = (np.zeros(3), np.eye(3))
            diags.append({
                "part": name, "part_id": env._parts[name].part.part_id,  # noqa: SLF001
                "camera": "privileged", "state": _resting_state(shape, rot),
                "pos_err_mm": 0.0, "yaw_err_deg": 0.0, "cost": 0.0, "fit_sec": 0.0,
            })
        return bias, diags

    if mode.startswith("noisy_"):
        mm = int(mode.split("_")[1].replace("mm", ""))
        deg = {2: 1, 5: 2, 10: 4, 20: 6}.get(mm, 2)
        for name in target_parts:
            pos, rot = env.part_pose(name)
            shape = env._parts[name].part.shape  # noqa: SLF001
            a = rng.uniform(0, 2 * math.pi)
            y = math.radians(deg) * rng.choice([-1, 1])
            dpos = np.array([math.cos(a), math.sin(a), 0.0]) * (mm / 1000.0)
            bias[name] = (dpos, rf.Rz(y))
            diags.append({
                "part": name, "part_id": env._parts[name].part.part_id,  # noqa: SLF001
                "camera": f"injected_{mm}mm", "state": _resting_state(shape, rot),
                "pos_err_mm": float(mm), "yaw_err_deg": float(deg), "cost": 0.0, "fit_sec": 0.0,
            })
        return bias, diags

    r = mujoco.Renderer(m, H, W)
    seg_body, rgb_img = {}, {}
    for cn in ("left", "right", "wrist"):
        r.enable_segmentation_rendering()
        r.update_scene(d, camera=cn)
        seg = r.render()
        ids = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
        seg_body[cn] = np.where(ids >= 0, m.geom_bodyid[np.clip(ids, 0, None)], -1)
        r.disable_segmentation_rendering()
        r.update_scene(d, camera=cn)
        rgb_img[cn] = r.render()[..., ::-1].copy()
    r.close()

    fix_b = m.body_mocapid.tolist().index(0)
    root = m.body("base_link").id

    def on_robot(b):
        while b > 0:
            if b == root:
                return True
            b = m.body_parentid[b]
        return False

    robot_bodies = {b for b in range(m.nbody) if on_robot(b)}
    part_px = {cn: np.isin(seg_body[cn], list(env.part_body.values())) for cn in seg_body}
    fix_px = {cn: seg_body[cn] == fix_b for cn in seg_body}
    rob_px = {cn: np.isin(seg_body[cn], list(robot_bodies)) for cn in seg_body}

    for name in target_parts:
        b = env.part_body[name]
        pos, rot = env.part_pose(name)
        part_obj = env._parts[name].part  # noqa: SLF001
        shape = part_obj.shape
        state = _resting_state(shape, rot)
        pieces = _part_pieces(env, name)
        is_bolt = shape == "bolt"
        flat = (state == "lying") if is_bolt else (state == "flat")

        if mode == "fitted_wrist_right":
            if (seg_body["wrist"] == b).sum() >= 80:
                use_cams = [("wrist", False)]
            else:
                use_cams = [("right", False)]
        elif mode == "fitted_nominal":
            use_cams = [("left", True), ("right", True)]
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if not flat:
            bias[name] = (np.zeros(3), np.eye(3))
            diags.append({
                "part": name, "part_id": part_obj.part_id,
                "camera": "+".join(c for c, _ in use_cams), "state": state,
                "pos_err_mm": 0.0, "yaw_err_deg": 0.0, "cost": None, "fit_sec": 0.0,
                "note": "non-flat resting state; fallback to true pose",
            })
            continue

        obs, cares, cams, used_names = [], [], [], []
        for cn, is_nom in use_cams:
            mk = (seg_body[cn] == b).astype(np.uint8)
            if mk.sum() < 80:
                continue
            k = np.ones((3, 3), np.uint8)
            mk = cv2.dilate(mk, k) if rng.random() < 0.5 else cv2.erode(mk, k)
            care = ~((rob_px[cn] | fix_px[cn] | part_px[cn]) & (seg_body[cn] != b))
            obs.append(rf.filled(mk))
            cares.append(care)
            cams.append(_cam_params(m, d, cn, nominal=is_nom, env=env))
            used_names.append(f"{cn}{'(nom)' if is_nom else ''}")

        if not obs:
            bias[name] = (np.zeros(3), np.eye(3))
            diags.append({
                "part": name, "part_id": part_obj.part_id, "camera": "none", "state": state,
                "pos_err_mm": 0.0, "yaw_err_deg": 0.0, "cost": None, "fit_sec": 0.0,
                "note": "not visible; fallback to true pose",
            })
            continue

        t0 = time.time()
        x, y, yaw, cst, nfev = rf.fit_part(obs, cares, cams, pieces, pos[2], rot)
        sec = time.time() - t0
        dpos = np.array([x - pos[0], y - pos[1], 0.0])
        dRz = rf.Rz(yaw)
        bias[name] = (dpos, dRz)
        per = 360 if is_bolt else (60 if shape == "nut" else 360)
        ye = abs((math.degrees(yaw) + per / 2) % per - per / 2)
        pos_mm = float(math.hypot(x - pos[0], y - pos[1]) * 1e3)
        yaw_deg = 0.0 if shape == "washer" else float(min(ye, 180 - ye) if is_bolt else ye)
        flipped = bool(is_bolt and ye > 90)

        cn0 = use_cams[0][0]
        cam0_true = _cam_params(m, d, cn0, nominal=False)
        crop_path = f"diag_{name}.jpg"
        _save_diag_crop(
            rgb_img[cn0], pieces, pos, rot, pos + dpos, dRz @ rot,
            cam0_true, f"{part_obj.part_id} ({'+'.join(used_names)}): {pos_mm:.1f}mm / {yaw_deg:.1f}deg",
            out_dir / crop_path,
        )

        diags.append({
            "part": name, "part_id": part_obj.part_id, "camera": "+".join(used_names), "state": state,
            "pos_err_mm": round(pos_mm, 2), "yaw_err_deg": round(yaw_deg, 2),
            "flipped": flipped, "cost": round(float(cst), 3), "fit_sec": round(sec, 2),
            "crop": crop_path,
        })
    return bias, diags


def _save_diag_crop(bgr, pieces, tpos, trot, epos, erot, cam, label, path: Path):
    vis = bgr.copy()
    all_uv = []
    for P in pieces:
        uv_t = rf.project(P @ trot.T + tpos, cam)
        uv_e = rf.project(P @ erot.T + epos, cam)
        all_uv.extend([uv_t, uv_e])
        cv2.polylines(vis, [cv2.convexHull(np.round(uv_t).astype(np.int32))], True, (60, 230, 80), 1, cv2.LINE_AA)
        cv2.polylines(vis, [cv2.convexHull(np.round(uv_e).astype(np.int32))], True, (240, 80, 240), 1, cv2.LINE_AA)
    uv_cat = np.vstack(all_uv)
    cx, cy = uv_cat.mean(axis=0)
    half = max(55, int(np.max(np.abs(uv_cat - [cx, cy])) + 24))
    x0, x1 = max(0, int(cx) - half), min(W, int(cx) + half)
    y0, y1 = max(0, int(cy) - half), min(H, int(cy) + half)
    crop = cv2.resize(vis[y0:y1, x0:x1], (280, 280), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(crop, (0, 0), (280, 24), (20, 20, 24), -1)
    cv2.putText(crop, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (235, 235, 240), 1, cv2.LINE_AA)
    cv2.putText(crop, "GREEN=true  MAGENTA=est", (6, 272), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def record_episode(task: str, seed: int, mode: str, stride: int = 4, max_steps: int = 1200) -> dict:
    tmeta = TASK_META[task]
    run_id = f"{task}__s{seed}__{mode}"
    out_dir = RUNS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = tmeta["spec"]
    task_arg = load_task_file(Path(spec), default_visibility="hidden") if str(spec).endswith(".json") else spec
    env = TabletopEnv(task_arg)
    env.render = False
    env.reset(seed)
    m, d = env.model, env.data

    target_parts = [g.part for g in env.task.goals]
    all_parts = list(env._parts.keys())  # noqa: SLF001
    pieces_map = {n: _part_pieces(env, n) for n in target_parts}

    renderer = mujoco.Renderer(m, H, W)
    fps = 20
    mp4_path = out_dir / "video.mp4"
    ff = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{TILE_W * 3}x{TILE_H + HUD_H}", "-pix_fmt", "bgr24",
            "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(mp4_path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    stage_events = []
    last_stage = None
    frame_idx = 0
    t0 = time.time()
    true_pose = env.part_pose
    true_seats = env.seats
    est_seats = true_seats
    bias: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    diags: list[dict] = []
    survey_steps = 0

    def est_pose(name, data=None):
        pos, rot = true_pose(name, data)
        if name in bias:
            dp, dR = bias[name]
            return pos + dp, dR @ rot
        return pos, rot

    def write_frame(step: int, stage: str, grip: float, goals_met: dict[str, bool], score: float, show_est: bool = True):
        nonlocal frame_idx
        tiles = []
        for cn in ("left", "right", "wrist"):
            renderer.disable_segmentation_rendering()
            renderer.update_scene(d, camera=cn)
            img = cv2.resize(renderer.render()[..., ::-1], (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
            cam = _cam_params(m, d, cn, nominal=False)
            _draw_seats(img, env, cam, tmeta["seats"])
            for pname in target_parts:
                tpos, trot = true_pose(pname)
                _draw_outline(img, pieces_map[pname], tpos, trot, cam, (60, 230, 80), 1)
                if show_est and mode != "true":
                    epos, erot = est_pose(pname)
                    _draw_outline(img, pieces_map[pname], epos, erot, cam, (240, 80, 240), 1)
            cv2.rectangle(img, (0, 0), (110, 22), (18, 18, 22), -1)
            cv2.putText(img, cn.upper(), (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 240), 1, cv2.LINE_AA)
            tiles.append(img)
        row = np.hstack(tiles)
        hud = np.full((HUD_H, TILE_W * 3, 3), (22, 24, 30), dtype=np.uint8)
        g_str = "  ".join(f"{k}={'OK' if v else '--'}" for k, v in goals_met.items())
        line1 = f"[{tmeta['code']}] {task}  seed={seed}  mode={mode}  step={step:4d}/{max_steps}  stage={stage}  {g_str}  score={score:.1f}"
        line2 = "Overlays: GREEN = true pose   MAGENTA = estimated pose fed to controller   YELLOW + = target seats"
        cv2.putText(hud, line1, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 242, 248), 1, cv2.LINE_AA)
        cv2.putText(hud, line2, (14, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (165, 175, 190), 1, cv2.LINE_AA)
        ff.stdin.write(np.vstack([row, hud]).tobytes())
        if frame_idx == 0:
            cv2.imwrite(str(out_dir / "thumb.jpg"), cv2.resize(row, (720, 135)), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        frame_idx += 1

    if mode in ("wrist_survey", "offline_rgb"):
        stage_events.append({"stage": "wrist_survey", "step": 0, "video_sec": 0.0})
        last_stage = "wrist_survey"
        write_frame(0, "wrist_survey", 1.0, {p: False for p in target_parts}, 0.0, show_est=False)
        fk = ws.WristFK()

        def on_survey_step(st_i: int, wp_name: str):
            if st_i % 2 == 0:
                write_frame(st_i, f"survey:{wp_name}", 1.0, {p: False for p in target_parts}, 0.0, show_est=False)

        use_rgb = mode == "offline_rgb"
        survey = ws.run_wrist_survey(env, fk, capture_seg=not use_rgb, renderer=renderer, on_step=on_survey_step)
        survey_steps = survey.steps
        fix_est = ws.estimate_fixture_pose(survey.frames)
        est_seats = fix_est.seats
        fit_names = [p for p in all_parts if not p.startswith("clutter")]
        if use_rgb:
            pclasses = {n: env._parts[n].part.part_id for n in fit_names}  # noqa: SLF001
            mask_prov = ws.RGBMaskProvider(pclasses)
        else:
            mask_prov = ws.MujocoSegMaskProvider(env)
        part_ests = ws.estimate_parts(env, survey.frames, fix_est, mask_prov, fit_names)

        gt_fix = env.fixture_pose
        fix_mm = float(math.hypot(fix_est.pose.x - gt_fix.x, fix_est.pose.y - gt_fix.y) * 1e3)
        fix_deg = float(abs((math.degrees(fix_est.pose.yaw - gt_fix.yaw) + 180.0) % 360.0 - 180.0))
        diags.append({
            "part": "fixture", "part_id": "cyan_fixture", "camera": "wrist_survey(HSV+FK)",
            "state": "fixed", "pos_err_mm": round(fix_mm, 2), "yaw_err_deg": round(fix_deg, 2),
            "cost": None, "fit_sec": round(fix_est.wall_sec, 2),
            "note": f"survey={survey.steps}st max_v={survey.max_flange_speed:.2f}m/s",
        })

        for name in fit_names:
            tpos, trot = true_pose(name)
            pe = part_ests[name]
            part_obj = env._parts[name].part  # noqa: SLF001
            true_state = _resting_state(part_obj.shape, trot)
            ws_true_state = "on_edge" if true_state == "edge" else true_state
            pmm, ydeg, flip = ws._part_errors(part_obj, pe.pos, pe.rot, tpos, trot, ws_true_state)  # noqa: SLF001
            dp = pe.pos - tpos
            dR = ws._min_symmetry_dR(part_obj, pe.rot, trot)  # noqa: SLF001
            bias[name] = (dp, dR)
            if name in target_parts:
                # Save crop from the best survey frame
                f_best = next((fr for fr in survey.frames if fr.name in pe.views_used), survey.frames[0])
                crop_path = f"diag_{name}.jpg"
                _save_diag_crop(
                    f_best.rgb[..., ::-1].copy(), pieces_map[name], tpos, trot, pe.pos, pe.rot,
                    f_best.cam, f"{part_obj.part_id} (wrist:{'+'.join(pe.views_used)}): {pmm:.1f}mm/{ydeg:.1f}deg",
                    out_dir / crop_path,
                )
                diags.append({
                    "part": name, "part_id": part_obj.part_id,
                    "camera": "wrist:" + "+".join(pe.views_used), "state": f"{pe.state} (true:{true_state})",
                    "pos_err_mm": round(pmm, 2), "yaw_err_deg": round(ydeg, 2),
                    "flipped": flip, "cost": round(float(pe.cost), 3), "fit_sec": round(pe.wall_sec, 2),
                    "crop": crop_path,
                })
    else:
        bias, diags = _estimate_initial_poses(env, target_parts, mode, seed, out_dir)

    if mode in ("wrist_survey", "offline_rgb") or task.startswith("h"):
        env.part_pose = est_pose
        env.seats = est_seats
        try:
            ctl = GeneralController(env)
        finally:
            env.part_pose = true_pose
            env.seats = true_seats
        get_stage = lambda: ctl.stage
        get_timeouts = lambda: list(ctl.failures)
        variant_desc = " + ".join(f"{env._parts[g.part].part.part_id}->{g.seat}" for g in env.task.goals)  # noqa: SLF001
    elif task == "bolt_to_tray":
        env.part_pose = est_pose
        try:
            ctl = ScriptedController(env, TRAY_INIT)
        finally:
            env.part_pose = true_pose
        phase_names = ["hover", "descend", "close", "lift", "to_tray", "lower", "release"]
        get_stage = lambda: phase_names[min(ctl.phase, len(phase_names) - 1)]
        get_timeouts = lambda: []
        variant_desc = f"{env._parts[target_parts[0]].part.part_id} -> tray"  # noqa: SLF001
    else:
        ctl = FixtureExpert(env, FIX_INIT)
        get_stage = lambda: ctl.stage
        get_timeouts = lambda: list(ctl.failures)
        variant_desc = "M16x50 bolt -> bore_m16 + M30 nut -> hex_m30"

    r = None
    rem_steps = max_steps - survey_steps
    for step_i in range(rem_steps):
        t = survey_steps + step_i
        st = get_stage()
        if st != last_stage:
            stage_events.append({"stage": st, "step": t, "video_sec": round(frame_idx / fps, 2)})
            last_stage = st

        env.part_pose = est_pose
        env.seats = est_seats
        try:
            dq, g = ctl.act()
        finally:
            env.part_pose = true_pose
            env.seats = true_seats

        r = env.step(JointDelta(values=tuple(float(v) for v in dq), gripper=float(g)))
        if t % stride == 0 or r.done:
            eval_goals = {p: bool(gs.met) for p, gs in zip(target_parts, env.evaluate().goals)}
            write_frame(t, get_stage(), float(g), eval_goals, float(r.score))
        if r.done:
            break

    ff.stdin.close()
    ff.wait()
    renderer.close()

    eval_goals = {p: bool(gs.met) for p, gs in zip(target_parts, env.evaluate().goals)}
    meta = {
        "run_id": run_id,
        "task": task,
        "task_code": tmeta["code"],
        "task_title": tmeta["title"],
        "variant_desc": variant_desc,
        "seed": seed,
        "mode": mode,
        "shortcuts": MODE_SHORTCUTS.get(mode, []),
        "success": bool(r.success),
        "score": round(float(r.score), 1),
        "steps": t + 1,
        "goals_met": eval_goals,
        "final_stage": get_stage(),
        "timeouts": get_timeouts(),
        "stages": stage_events,
        "diagnostics": diags,
        "video": "video.mp4",
        "thumb": "thumb.jpg",
        "video_fps": fps,
        "video_sec": round(frame_idx / fps, 2),
        "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "wall_sec": round(time.time() - t0, 1),
    }
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2))
    print(f"[{tmeta['code']} {run_id}] success={meta['success']} score={meta['score']} steps={meta['steps']} goals={eval_goals} ({meta['wall_sec']}s)")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_and_nut_to_fixture", choices=list(TASK_META))
    ap.add_argument("--mode", default="offline_rgb", choices=["true", "offline_rgb", "wrist_survey", "fitted_wrist_right", "fitted_nominal", "noisy_5mm", "noisy_10mm"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
    ap.add_argument("--stride", type=int, default=4)
    args = ap.parse_args()
    for s in args.seeds:
        record_episode(args.task, s, args.mode, stride=args.stride)


if __name__ == "__main__":
    main()
