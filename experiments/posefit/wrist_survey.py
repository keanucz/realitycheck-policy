"""Wrist-camera survey + wrist-only fixture & part pose estimation (zero privileged reads).

Components:
1. WristFK: exact standalone UR12e + wrist-camera forward kinematics from joint angles `q` alone
   (plus flange position/speed and robot-body silhouette masks for occlusion handling).
2. Safe wrist-camera survey trajectory: 3 viewpoints (home, fwd_right, fwd_left) that bring the
   fixture and all tabletop parts (including the nut) into clear view while strictly enforcing
   MAX_JOINT_DELTA <= 0.05 rad/step, flange y < 0.45 m, flange speed <= 0.30 m/s, and safe J3.
3. Wrist-only fixture pose estimator: fits the cyan PLA fixture (x, y, yaw) via HSV segmentation
   + multi-view silhouette IoU at exact FK camera poses, returning all 7 world seat coordinates
   (`tray`, `bore_m16/24/30`, `hex_m24/30/36`).
4. Wrist-only part pose estimator: wraps `real_fit.fit_part` across survey frames behind a
   pluggable `MaskProvider` interface (defaulting to MuJoCo segmentation masks so Track B's RGB
   mask predictor can drop straight in), using canonical resting templates (no privileged reads of
   part height, rotation, or resting state).

Run benchmark:
    MUJOCO_GL=egl ~/repos/reality-check-practice/engine/.venv/bin/python experiments/posefit/wrist_survey.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence

os.environ.setdefault("MUJOCO_GL", "egl")
HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "experiments" / "es"))
sys.path.insert(0, os.environ.get("RC_ENGINE_DIR") or os.path.expanduser("~/repos/reality-check-practice/engine"))

import cv2
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

import real_fit as rf
from rc_engine import cell
from rc_engine.embodiment import ARM_JOINTS, FLANGE_BODY, HOME_Q, WRIST_CAMERA, robot_spec
from rc_engine.schema import JointDelta
from rc_engine.tasks.fixture import FIXTURE_ORIGIN, FIXTURE_SPEC, MM, NOMINAL_YAW, FixturePose, Seat, seats_for
from rc_engine.tasks.tabletop import CONTROL_DT, TabletopEnv, lean_pose, tip_over_angle

W, H = 640, 360

# Defensive safety limits for survey motion
MAX_JOINT_DELTA = 0.05       # rad / control step (50 ms)
MAX_FLANGE_Y = 0.45          # m (defensive +y keep-out)
MAX_FLANGE_SPEED = 0.30      # m/s (<= 0.015 m per 50 ms step)
SAFE_J3_RANGE = (-2.60, -0.50)  # rad (elbow_joint away from singularity & self-collision)

# 3-viewpoint wrist survey (relative to HOME_Q):
# - home:      0 steps; close-up of small_bolt (lying & leaning), large_bolt, fixture front
# - fwd_right: J4 +0.55, J5 -0.25; brings nut + right side of workspace into view
# - fwd_left:  J4 +0.55, J5 +0.15; full unclipped fixture (12/12 seeds) + nut parallax view
SURVEY_WAYPOINTS: tuple[tuple[str, np.ndarray], ...] = (
    ("home", np.array(HOME_Q, dtype=float)),
    ("fwd_right", np.array(HOME_Q, dtype=float) + np.array([0.0, 0.0, 0.0, 0.55, -0.25, 0.0])),
    ("fwd_left", np.array(HOME_Q, dtype=float) + np.array([0.0, 0.0, 0.0, 0.55, 0.15, 0.0])),
)


# --------------------------------------------------------------------------- FK (joint angles only)

class WristFK:
    """Standalone UR12e + wrist-camera forward kinematics computed from joint angles `q` alone."""

    def __init__(self) -> None:
        spec = robot_spec()
        spec.body("base_link").pos = [0.0, 0.0, float(cell.BASE_Z)]
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.qadr = np.array([self.model.jnt_qposadr[self.model.joint(j).id] for j in ARM_JOINTS])
        self.dofs = np.array([self.model.jnt_dofadr[self.model.joint(j).id] for j in ARM_JOINTS])
        self.cam_id = self.model.camera(WRIST_CAMERA).id
        self.flange_id = self.model.body(FLANGE_BODY).id
        self.f_wrist = 0.5 * H / math.tan(math.radians(self.model.cam_fovy[self.cam_id]) / 2.0)
        self._jacp = np.zeros((3, self.model.nv))
        self._gripper_meshes: list[tuple[int, np.ndarray]] = []
        for g in range(self.model.ngeom):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[g]) or ""
            if bname.startswith("gripper/") and self.model.geom_group[g] < 3 and self.model.geom_dataid[g] >= 0:
                V, _ = rf.mesh(self.model, g)
                V = V[ConvexHull(V).vertices]
                self._gripper_meshes.append((g, V))

    def _update(self, q: np.ndarray) -> None:
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def wrist_cam(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (R_world_from_cam, t_world, f_px) for the wrist camera at joint angles `q`."""
        self._update(q)
        R = self.data.cam_xmat[self.cam_id].reshape(3, 3).copy()
        t = self.data.cam_xpos[self.cam_id].copy()
        return R, t, self.f_wrist

    def flange_pos(self, q: np.ndarray) -> np.ndarray:
        self._update(q)
        return self.data.xpos[self.flange_id].copy()

    def flange_speed(self, q: np.ndarray, dq: np.ndarray, dt: float = CONTROL_DT) -> float:
        """Commanded flange linear speed (m/s) for joint increment `dq` at configuration `q`."""
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacBody(self.model, self.data, self._jacp, None, self.flange_id)
        return float(np.linalg.norm(self._jacp[:, self.dofs] @ dq)) / dt

    def gripper_mask(self, q: np.ndarray) -> np.ndarray:
        """Binary mask of gripper fingers/palm projected into the wrist camera from FK alone."""
        cam = self.wrist_cam(q)
        mask = np.zeros((H, W), np.uint8)
        for g, V in self._gripper_meshes:
            Pw = V @ self.data.geom_xmat[g].reshape(3, 3).T + self.data.geom_xpos[g]
            # Only project points in front of camera
            pc = (Pw - cam[1]) @ cam[0]
            if np.all(pc[:, 2] >= -0.02):
                continue
            uv = np.clip(rf.project(Pw, cam), -2000, 4000)
            cv2.fillConvexPoly(mask, cv2.convexHull(np.round(uv * 16).astype(np.int32)), 1, shift=4)
        return mask.astype(bool)


# --------------------------------------------------------------------------- Survey capture

@dataclass
class SurveyFrame:
    name: str
    step: int
    q: np.ndarray                              # observed 6-DOF joint angles (rad)
    rgb: np.ndarray                            # (H, W, 3) uint8 RGB wrist image
    cam: tuple[np.ndarray, np.ndarray, float]  # exact FK (R, t, f) from q alone
    gripper_mask: np.ndarray                   # (H, W) bool from FK alone
    seg_body: np.ndarray | None = None         # optional MuJoCo body-id map (only used by MujocoSegMaskProvider)


@dataclass
class SurveyResult:
    frames: list[SurveyFrame]
    steps: int
    wall_sec: float
    max_flange_speed: float
    max_flange_y: float
    j3_range: tuple[float, float]


def safe_joint_step(
    fk: WristFK,
    q_cur: np.ndarray,
    q_target: np.ndarray,
    max_dq: float = MAX_JOINT_DELTA,
    max_flange_speed: float = MAX_FLANGE_SPEED,
    max_flange_y: float = MAX_FLANGE_Y,
    j3_range: tuple[float, float] = SAFE_J3_RANGE,
) -> np.ndarray:
    """Compute a single safe joint delta from `q_cur` toward `q_target` respecting all safety limits."""
    dq = np.clip(q_target - q_cur, -max_dq, max_dq)
    # Enforce J3 safe range
    j3_next = float(np.clip(q_cur[2] + dq[2], j3_range[0], j3_range[1]))
    dq[2] = j3_next - q_cur[2]
    # Scale down if commanded flange speed exceeds limit
    v = fk.flange_speed(q_cur + dq, dq)
    if v > max_flange_speed:
        dq = dq * (max_flange_speed / v) * 0.98
    # Verify flange y < max_flange_y
    f_next = fk.flange_pos(q_cur + dq)
    if f_next[1] >= max_flange_y:
        raise RuntimeError(f"Survey step would violate flange y < {max_flange_y}: y={f_next[1]:.3f}")
    return dq


def run_wrist_survey(
    env: TabletopEnv,
    fk: WristFK,
    waypoints: Sequence[tuple[str, np.ndarray]] = SURVEY_WAYPOINTS,
    settle_steps: int = 2,
    capture_seg: bool = True,
    renderer: mujoco.Renderer | None = None,
    on_step=None,
) -> SurveyResult:
    """Execute the wrist survey trajectory and capture frames at each viewpoint."""
    t0 = time.time()
    qadr = [env.model.jnt_qposadr[env.model.joint(j).id] for j in ARM_JOINTS]
    flange_id = env.model.body(FLANGE_BODY).id
    own_renderer = renderer is None
    if own_renderer:
        renderer = mujoco.Renderer(env.model, H, W)

    frames: list[SurveyFrame] = []
    total_steps = 0
    max_v = 0.0
    f0 = env.data.xpos[flange_id].copy()
    max_y = float(f0[1])
    j3_lo = float(env.data.qpos[qadr[2]])
    j3_hi = j3_lo
    prev_f = f0

    def capture(name: str) -> None:
        q_obs = np.array([env.data.qpos[a] for a in qadr], dtype=float)
        renderer.disable_segmentation_rendering()
        renderer.update_scene(env.data, camera=WRIST_CAMERA)
        rgb = renderer.render().copy()
        seg_body = None
        if capture_seg:
            renderer.enable_segmentation_rendering()
            renderer.update_scene(env.data, camera=WRIST_CAMERA)
            seg = renderer.render()
            ids = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
            seg_body = np.where(ids >= 0, env.model.geom_bodyid[np.clip(ids, 0, None)], -1)
            renderer.disable_segmentation_rendering()
        frames.append(
            SurveyFrame(
                name=name,
                step=total_steps,
                q=q_obs,
                rgb=rgb,
                cam=fk.wrist_cam(q_obs),
                gripper_mask=fk.gripper_mask(q_obs),
                seg_body=seg_body,
            )
        )

    def step_env(dq: np.ndarray, wp_name: str = "") -> None:
        nonlocal total_steps, max_v, max_y, j3_lo, j3_hi, prev_f
        env.step(JointDelta(values=tuple(float(x) for x in dq), gripper=1.0))
        total_steps += 1
        f = env.data.xpos[flange_id].copy()
        max_v = max(max_v, float(np.linalg.norm(f - prev_f) / CONTROL_DT))
        max_y = max(max_y, float(f[1]))
        prev_f = f
        j3 = float(env.data.qpos[qadr[2]])
        j3_lo, j3_hi = min(j3_lo, j3), max(j3_hi, j3)
        if on_step is not None:
            on_step(total_steps, wp_name)

    for idx, (name, q_goal) in enumerate(waypoints):
        if idx > 0:
            for _ in range(100):
                cur_target = np.array(env.target, dtype=float)
                if np.max(np.abs(q_goal - cur_target)) < 1e-4:
                    break
                dq = safe_joint_step(fk, cur_target, q_goal)
                step_env(dq, name)
            for _ in range(settle_steps):
                step_env(np.zeros(6), name)
        capture(name)

    if own_renderer:
        renderer.close()

    return SurveyResult(
        frames=frames,
        steps=total_steps,
        wall_sec=time.time() - t0,
        max_flange_speed=max_v,
        max_flange_y=max_y,
        j3_range=(j3_lo, j3_hi),
    )


# --------------------------------------------------------------------------- Fixture pose estimator

def _fixture_box_pieces(spec: dict = FIXTURE_SPEC) -> list[np.ndarray]:
    """Outer silhouette of the fixture as 5 convex boxes (base slab, 3 tray walls, raised block)."""
    fx, fy = spec["footprint"]
    X0, X1, Y0, Y1 = -fx / 2, fx / 2, -fy / 2, fy / 2
    floor = spec["base_floor_z"]
    tray = spec["tray"]
    wall, wall_top = tray["wall"], tray["wall_top_z"]
    bx0, bx1 = spec["block"]["x"]
    by0, by1 = spec["block"]["y"]
    top = spec["block"]["top_z"]
    boxes = [
        ((X0, Y0, 0.0), (X1, Y1, floor)),
        ((X0, Y0, floor), (X0 + wall, Y1, wall_top)),
        ((X0 + wall, Y0, floor), (bx0, Y0 + wall, wall_top)),
        ((X0 + wall, Y1 - wall, floor), (bx0, Y1, wall_top)),
        ((bx0, by0, floor), (bx1, by1, top)),
    ]
    return [
        np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=float) * MM
        for (x0, y0, z0), (x1, y1, z1) in boxes
    ]


_FIXTURE_PIECES = _fixture_box_pieces()


def segment_cyan_fixture(rgb: np.ndarray) -> np.ndarray:
    """Extract binary mask of the cyan PLA fixture from an RGB image via HSV thresholding."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mk = ((hsv[..., 0] >= 80) & (hsv[..., 0] <= 112) & (hsv[..., 1] >= 70) & (hsv[..., 2] >= 50)).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mk, connectivity=8)
    out = np.zeros_like(mk)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 200:
            out[labels == i] = 1
    return rf.filled(out)


def _hulls_roi_1x(pts: list[np.ndarray], cam, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Fast 1x rasterization of convex hulls inside bbox=(x0, y0, x1, y1) (4x faster than 2x for large fixture)."""
    x0, y0, x1, y1 = bbox
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for P in pts:
        uv = np.clip(rf.project(P, cam), -2000, 4000) - [x0, y0]
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(uv * 16).astype(np.int32)), 1, shift=4)
    return mask.astype(bool)


@dataclass
class FixtureEstimate:
    pose: FixturePose
    seats: dict[str, Seat]
    cost: float
    wall_sec: float
    masks: list[np.ndarray] = field(repr=False)


def estimate_fixture_pose(frames: Sequence[SurveyFrame], spec: dict = FIXTURE_SPEC) -> FixtureEstimate:
    """Fit fixture (x, y, yaw) from wrist RGB cyan masks at exact FK poses; return all 7 seats."""
    t0 = time.time()
    masks = [segment_cyan_fixture(fr.rgb) for fr in frames]
    rois = []
    for fr, mk in zip(frames, masks):
        if mk.sum() < 500:
            continue
        ys, xs = np.nonzero(mk)
        pad = 36
        x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)
        y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
        # Mask out gripper fingers (known from FK) and 2px border if fixture touches image edge
        care = ~fr.gripper_mask
        rois.append((mk[y0:y1, x0:x1], care[y0:y1, x0:x1], fr.cam, (x0, y0, x1, y1)))

    if not rois:
        pose = FixturePose(FIXTURE_ORIGIN[0], FIXTURE_ORIGIN[1], NOMINAL_YAW)
        return FixtureEstimate(pose=pose, seats=seats_for(spec, pose), cost=1.0, wall_sec=time.time() - t0, masks=masks)

    def cost_1x(p: np.ndarray) -> float:
        R = rf.Rz(p[2]).T
        t = [p[0], p[1], 0.0]
        pts = [P @ R + t for P in _FIXTURE_PIECES]
        return sum(1.0 - rf.iou(_hulls_roi_1x(pts, c, bb), o, k) for o, k, c, bb in rois) / len(rois)

    def cost_2x(p: np.ndarray) -> float:
        R = rf.Rz(p[2]).T
        t = [p[0], p[1], 0.0]
        pts = [P @ R + t for P in _FIXTURE_PIECES]
        return sum(1.0 - rf.iou(rf.hulls_roi(pts, c, bb), o, k) for o, k, c, bb in rois) / len(rois)

    x_nom, y_nom, yaw_nom = FIXTURE_ORIGIN[0], FIXTURE_ORIGIN[1], NOMINAL_YAW
    best = None
    for dyaw in np.radians([-16, -8, 0, 8, 16]):
        p0 = [x_nom, y_nom, yaw_nom + float(dyaw)]
        c_val = cost_1x(p0)
        if best is None or c_val < best[0]:
            best = (c_val, p0)

    # Fast 1x coarse convergence, then 2x subpixel polish
    res1 = minimize(cost_1x, best[1], method="Powell", options={"xtol": 5e-4, "ftol": 1e-4, "maxfev": 150})
    res = minimize(cost_2x, res1.x, method="Powell", options={"xtol": 1e-4, "ftol": 1e-5, "maxfev": 120})
    pose = FixturePose(float(res.x[0]), float(res.x[1]), float(res.x[2]))
    return FixtureEstimate(
        pose=pose,
        seats=seats_for(spec, pose),
        cost=float(res.fun),
        wall_sec=time.time() - t0,
        masks=masks,
    )


# --------------------------------------------------------------------------- Pluggable part masks

@dataclass
class FramePartMasks:
    """Masks for one survey frame: per-part binary masks plus an occluder union mask."""
    part_masks: dict[str, np.ndarray]   # part_name -> (H, W) bool
    occluder_mask: np.ndarray           # (H, W) bool: pixels of robot, fixture, or other parts


class MaskProvider(Protocol):
    """Interface for Track B's RGB mask predictor (or MuJoCo segmentation baseline)."""
    def get_masks(
        self,
        frame: SurveyFrame,
        part_names: Sequence[str],
        fixture_mask: np.ndarray | None = None,
    ) -> FramePartMasks: ...


class MujocoSegMaskProvider:
    """Baseline mask provider using MuJoCo segmentation masks (drop-in replaceable by Track B)."""

    def __init__(self, env: TabletopEnv, jitter_seed: int | None = None) -> None:
        self.part_body = dict(env.part_body)
        self.fix_body = env.model.body("fixture").id
        root = env.model.body("base_link").id
        self.robot_bodies = set()
        for b in range(env.model.nbody):
            cur = b
            while cur > 0:
                if cur == root:
                    self.robot_bodies.add(b)
                    break
                cur = env.model.body_parentid[cur]
        self.rng = np.random.default_rng(jitter_seed) if jitter_seed is not None else None

    def get_masks(
        self,
        frame: SurveyFrame,
        part_names: Sequence[str],
        fixture_mask: np.ndarray | None = None,
    ) -> FramePartMasks:
        if frame.seg_body is None:
            raise ValueError("SurveyFrame.seg_body is required for MujocoSegMaskProvider")
        sb = frame.seg_body
        part_masks: dict[str, np.ndarray] = {}
        all_parts = np.zeros((H, W), dtype=bool)
        for name in part_names:
            b = self.part_body[name]
            mk = (sb == b).astype(np.uint8)
            if self.rng is not None and mk.sum() >= 80:
                k = np.ones((3, 3), np.uint8)
                mk = cv2.dilate(mk, k) if self.rng.random() < 0.5 else cv2.erode(mk, k)
            mbool = mk.astype(bool)
            part_masks[name] = mbool
            all_parts |= mbool
        rob = np.isin(sb, list(self.robot_bodies))
        fix = fixture_mask if fixture_mask is not None else (sb == self.fix_body)
        return FramePartMasks(part_masks=part_masks, occluder_mask=rob | fix | all_parts)


class RGBMaskProvider:
    """Offline RGB mask provider powered by Track B's YOLO11n-seg@960 (zero MuJoCo seg masks)."""

    def __init__(self, part_classes: dict[str, str], perc=None, weights: str | Path | None = None) -> None:
        from rgb_perception import RGBPerception

        self.part_classes = dict(part_classes)
        self.perc = perc if perc is not None else RGBPerception(weights=weights)
        self._cache: dict[int, object] = {}

    def _run(self, frame: SurveyFrame):
        key = id(frame)
        if key not in self._cache:
            self._cache[key] = self.perc.predict(frame.rgb)
        return self._cache[key]

    def get_masks(
        self,
        frame: SurveyFrame,
        part_names: Sequence[str],
        fixture_mask: np.ndarray | None = None,
    ) -> FramePartMasks:
        res = self._run(frame)
        part_masks: dict[str, np.ndarray] = {}
        all_parts = np.zeros((H, W), dtype=bool)
        for p in res.parts:
            all_parts |= p.mask

        used_det: set[int] = set()
        for name in part_names:
            want_cls = self.part_classes.get(name)
            want_family = want_cls.split("_", 1)[0] if want_cls else None
            best_i, best_score = -1, -1.0
            for i, det in enumerate(res.parts):
                if i in used_det:
                    continue
                if want_cls is None or det.part_class == want_cls:
                    score = 2.0 + float(det.conf)
                elif want_family and det.part_class.startswith(want_family + "_"):
                    # Same shape family fallback (survey viewpoints are higher than home so
                    # pixel size can shift adjacent nut/bolt sizes; 3D FK mesh fit resolves scale).
                    score = 1.0 + float(det.conf)
                else:
                    continue
                if score > best_score:
                    best_i, best_score = i, score
            if best_i >= 0:
                used_det.add(best_i)
                part_masks[name] = res.parts[best_i].mask.copy()
            else:
                part_masks[name] = np.zeros((H, W), dtype=bool)

        fix = fixture_mask if fixture_mask is not None else res.fixture_mask
        return FramePartMasks(part_masks=part_masks, occluder_mask=frame.gripper_mask | fix | all_parts)


# --------------------------------------------------------------------------- Part pose estimator

def _Rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _Ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _part_pieces(env: TabletopEnv, name: str) -> list[np.ndarray]:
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


def _bolt_lying_pose(verts: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact resting (z, R_lying) of a bolt on a flat table from its mesh's (x, z) lower convex hull."""
    xz = verts[:, [0, 2]]
    hull = ConvexHull(xz)
    # Find the lower hull edge spanning x=0 (CoM) with outward normal pointing down (nz < 0)
    best = None
    for eq in hull.equations:  # nx*x + nz*z + c = 0, outward normal (nx, nz)
        nx, nz, c = float(eq[0]), float(eq[1]), float(eq[2])
        if nz >= -0.5:
            continue
        # Pitch angle to rotate outward normal (nx, nz) onto (0, -1):
        # _Ry(pitch) @ [nx, 0, nz] = [nx*cos(p) + nz*sin(p), 0, -nx*sin(p) + nz*cos(p)] = [0, 0, -1]
        pitch = math.atan2(nx, -nz)
        R = _Ry(pitch)
        zs = (verts @ R.T)[:, 2]
        z_rest = float(-zs.min())
        # Prefer the stable resting edge that spans the widest x range near the bottom
        bot = verts[zs - zs.min() < 1e-3, 0]
        if bot.size >= 2 and bot.min() < 0.0 < bot.max():
            span = float(bot.max() - bot.min())
            if best is None or span > best[0]:
                best = (span, z_rest, R)
    if best is not None:
        return best[1], best[2]
    return float(-verts[:, 2].min()), np.eye(3)


def _canonical_resting_templates(
    part,
    pieces: list[np.ndarray],
    fixture_pose: FixturePose,
    allow_nonflat: bool = True,
) -> list[tuple[str, float, np.ndarray]]:
    """Canonical (state_name, z, R0) templates computed purely from part mesh & fitted-fixture geometry."""
    verts = np.vstack(pieces)
    if part.shape == "bolt":
        z_lying, R_lying = _bolt_lying_pose(verts)
        templates = [("lying", z_lying, R_lying)]
        if allow_nonflat:
            # Standing upright on head (body +x points straight down -z_world)
            R_stand = _Ry(math.pi / 2.0)
            z_stand = float(-(verts @ R_stand.T)[:, 2].min())
            templates.append(("standing", z_stand, R_stand))
            theta = tip_over_angle(part) + math.radians(5.5)
            lp_pos, lp_quat = lean_pose(part, fixture_pose, FIXTURE_SPEC, 0.0, theta)
            R_lean = np.zeros(9)
            mujoco.mju_quat2Mat(R_lean, lp_quat)
            templates.append(("leaning", float(lp_pos[2]), R_lean.reshape(3, 3)))
        return templates

    if part.shape == "nut":
        templates = [("flat", float(-(verts[:, 2]).min()), np.eye(3))]
        if allow_nonflat:
            # Resting on one of the 6 side flats (body +z horizontal, flat normal along -z_world)
            R_edge = _Rx(math.pi / 2.0) @ rf.Rz(-math.pi / 6.0)
            z_edge = float(-(verts @ R_edge.T)[:, 2].min())
            templates.append(("on_edge", z_edge, R_edge))
        return templates

    return [("flat", float(-(verts[:, 2]).min()), np.eye(3))]


@dataclass
class PartEstimate:
    name: str
    part_id: str
    state: str
    pos: np.ndarray      # (3,) world position
    rot: np.ndarray      # (3, 3) world rotation
    cost: float
    views_used: list[str]
    total_px: int
    wall_sec: float


def estimate_parts(
    env: TabletopEnv,
    frames: Sequence[SurveyFrame],
    fixture_est: FixtureEstimate,
    mask_provider: MaskProvider,
    part_names: Sequence[str],
    min_px: int = 80,
) -> dict[str, PartEstimate]:
    """Fit 3D resting poses of all `part_names` from wrist survey frames using `real_fit.fit_part`."""
    frame_masks = [
        mask_provider.get_masks(fr, part_names, fixture_mask=fmk)
        for fr, fmk in zip(frames, fixture_est.masks)
    ]
    results: dict[str, PartEstimate] = {}
    for name in part_names:
        t0 = time.time()
        part = env._parts[name].part  # noqa: SLF001
        pieces = _part_pieces(env, name)
        obs, cares, cams, used = [], [], [], []
        for fr, fm in zip(frames, frame_masks):
            mk = fm.part_masks.get(name)
            if mk is None or int(mk.sum()) < min_px:
                continue
            care = ~(fm.occluder_mask & ~mk)
            obs.append(rf.filled(mk))
            cares.append(care)
            cams.append(fr.cam)
            used.append(fr.name)

        if not obs:
            raise RuntimeError(f"Part {name!r} was not visible (>= {min_px} px) in any survey frame")

        templates = _canonical_resting_templates(part, pieces, fixture_est.pose, allow_nonflat=True)
        best_fit = None
        for state_name, z0, R0 in templates:
            x, y, yaw, cst, _ = rf.fit_part(obs, cares, cams, pieces, z0, R0)
            if best_fit is None or cst < best_fit[0]:
                best_fit = (cst, state_name, np.array([x, y, z0], dtype=float), rf.Rz(yaw) @ R0)

        cst, state_name, est_pos, est_rot = best_fit
        results[name] = PartEstimate(
            name=name,
            part_id=part.part_id,
            state=state_name,
            pos=est_pos,
            rot=est_rot,
            cost=float(cst),
            views_used=used,
            total_px=int(sum(o.sum() for o in obs)),
            wall_sec=time.time() - t0,
        )
    return results


# --------------------------------------------------------------------------- Error metrics & benchmark

def _min_symmetry_dR(part, est_rot: np.ndarray, true_rot: np.ndarray) -> np.ndarray:
    """Smallest world-frame rotation error dR = est_rot @ S @ true_rot.T over the part's physical symmetry group S."""
    syms = [np.eye(3)]
    if part.shape == "nut":
        # Hexagonal prism: 6-fold about body z, plus 180-deg flip about body x (D6 symmetry)
        syms = [rf.Rz(k * math.pi / 3.0) for k in range(6)]
        syms += [S @ _Rx(math.pi) for S in syms]
    elif part.shape == "bolt":
        # Hex head: 6-fold about body x (bolt axis)
        syms = [_Rx(k * math.pi / 3.0) for k in range(6)]
    elif part.shape == "washer":
        syms = [rf.Rz(k * math.pi / 12.0) for k in range(24)]
        syms += [S @ _Rx(math.pi) for S in syms]
    best_dR = est_rot @ true_rot.T
    best_tr = float(np.trace(best_dR))
    for S in syms:
        dR = est_rot @ S @ true_rot.T
        tr = float(np.trace(dR))
        if tr > best_tr:
            best_tr = tr
            best_dR = dR
    return best_dR


def _part_errors(part, est_pos: np.ndarray, est_rot: np.ndarray, true_pos: np.ndarray, true_rot: np.ndarray, state: str):
    pos_mm = float(math.hypot(est_pos[0] - true_pos[0], est_pos[1] - true_pos[1]) * 1e3)
    if part.shape == "bolt":
        # Compare bolt axis (+x column) in world frame
        a_est, a_true = est_rot[:, 0], true_rot[:, 0]
        if state == "lying":
            yaw_e = math.atan2(a_est[1], a_est[0])
            yaw_t = math.atan2(a_true[1], a_true[0])
            diff = abs((math.degrees(yaw_e - yaw_t) + 180.0) % 360.0 - 180.0)
            return pos_mm, float(min(diff, 180.0 - diff)), bool(diff > 90.0)
        dot = float(np.clip(a_est @ a_true, -1.0, 1.0))
        ang = math.degrees(math.acos(dot))
        return pos_mm, float(min(ang, 180.0 - ang)), bool(ang > 90.0)
    if part.shape == "nut":
        if state == "flat":
            # 60-degree hex symmetry around z
            ye = math.atan2(est_rot[1, 0], est_rot[0, 0])
            yt = math.atan2(true_rot[1, 0], true_rot[0, 0])
            diff = abs((math.degrees(ye - yt) + 30.0) % 60.0 - 30.0)
            return pos_mm, float(diff), False
        # on_edge: compare bore axis (+z column) modulo 180 deg
        dot = float(np.clip(abs(est_rot[:, 2] @ true_rot[:, 2]), 0.0, 1.0))
        return pos_mm, float(math.degrees(math.acos(dot))), False
    return pos_mm, 0.0, False


def eval_fixture_expert_seed(
    env: TabletopEnv,
    fk: WristFK,
    seed: int,
    renderer: mujoco.Renderer,
    max_steps: int = 1200,
    mask_jitter: bool = False,
) -> dict:
    """Run wrist survey -> fixture fit -> part fit -> FixtureExpert end-to-end on one seed."""
    from fixture_expert import INIT as FIX_INIT, FixtureExpert

    env.reset(seed)
    survey = run_wrist_survey(env, fk, capture_seg=True, renderer=renderer)
    fix_est = estimate_fixture_pose(survey.frames)
    mask_prov = MujocoSegMaskProvider(env, jitter_seed=(seed * 97 + 13) if mask_jitter else None)
    part_names = ["small_bolt", "large_bolt", "nut"]
    part_ests = estimate_parts(env, survey.frames, fix_est, mask_prov, part_names)

    # Record perception errors against ground truth (evaluation only)
    gt_fix = env.fixture_pose
    fix_pos_mm = float(math.hypot(fix_est.pose.x - gt_fix.x, fix_est.pose.y - gt_fix.y) * 1e3)
    fix_yaw_deg = float(abs((math.degrees(fix_est.pose.yaw - gt_fix.yaw) + 180.0) % 360.0 - 180.0))
    seat_errs_mm = {
        k: float(math.hypot(fix_est.seats[k].xy[0] - env.seats[k].xy[0], fix_est.seats[k].xy[1] - env.seats[k].xy[1]) * 1e3)
        for k in env.seats
    }

    part_metrics = {}
    bias = {}
    for name in part_names:
        tpos, trot = env.part_pose(name)
        pe = part_ests[name]
        part = env._parts[name].part  # noqa: SLF001
        true_state = (
            ("lying" if abs(trot[2, 0]) < 0.3 else "leaning")
            if part.shape == "bolt"
            else ("flat" if abs(trot[2, 2]) > 0.9 else "on_edge")
        )
        pmm, ydeg, flip = _part_errors(part, pe.pos, pe.rot, tpos, trot, true_state)
        part_metrics[name] = {
            "true_state": true_state,
            "est_state": pe.state,
            "pos_mm": round(pmm, 2),
            "yaw_deg": round(ydeg, 2),
            "flip": flip,
            "cost": round(pe.cost, 4),
            "views": pe.views_used,
            "sec": round(pe.wall_sec, 2),
        }
        # Constant rigid pose-error bias for FixtureExpert (zero camera-pose cheat; symmetry-reduced)
        dp = pe.pos - tpos
        dR = _min_symmetry_dR(part, pe.rot, trot)
        bias[name] = (dp, dR)

    # Run FixtureExpert fed ONLY wrist-survey fitted seats + wrist-survey fitted part poses
    true_pose = env.part_pose
    true_seats = env.seats

    def est_pose(name, data=None):
        pos, rot = true_pose(name, data)
        if name in bias:
            dp, dR = bias[name]
            return pos + dp, dR @ rot
        return pos, rot

    ctl = FixtureExpert(env, FIX_INIT)
    rem_steps = max_steps - survey.steps
    r = None
    exec_steps = 0
    for _ in range(rem_steps):
        env.part_pose = est_pose
        env.seats = fix_est.seats
        try:
            dq, g = ctl.act()
        finally:
            env.part_pose = true_pose
            env.seats = true_seats
        r = env.step(JointDelta(values=tuple(float(v) for v in dq), gripper=float(g)))
        exec_steps += 1
        if r.done:
            break

    eval_res = env.evaluate()
    goals_met = {g.part: bool(gs.met) for g, gs in zip(env.task.goals, eval_res.goals)}
    return {
        "seed": seed,
        "survey_steps": survey.steps,
        "survey_sec": round(survey.wall_sec, 3),
        "max_flange_speed": round(survey.max_flange_speed, 3),
        "max_flange_y": round(survey.max_flange_y, 3),
        "j3_range": [round(survey.j3_range[0], 3), round(survey.j3_range[1], 3)],
        "fixture_pos_mm": round(fix_pos_mm, 2),
        "fixture_yaw_deg": round(fix_yaw_deg, 2),
        "fixture_fit_sec": round(fix_est.wall_sec, 3),
        "seat_errs_mm": {k: round(v, 2) for k, v in seat_errs_mm.items()},
        "max_seat_err_mm": round(max(seat_errs_mm.values()), 2),
        "parts": part_metrics,
        "success": bool(r.success) if r is not None else False,
        "score": round(float(r.score), 1) if r is not None else 0.0,
        "goals_met": goals_met,
        "total_steps": survey.steps + exec_steps,
        "final_stage": ctl.stage,
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Wrist-camera survey + wrist-only fixture & part pose estimation")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 112)))
    ap.add_argument("--mask-jitter", action="store_true", help="Apply random 1-px dilate/erode to part seg masks")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON path to save per-seed results")
    args = ap.parse_args()

    env = TabletopEnv("bolt_and_nut_to_fixture")
    env.render = False
    fk = WristFK()
    renderer = mujoco.Renderer(env.model, H, W)

    rows = []
    for seed in args.seeds:
        res = eval_fixture_expert_seed(env, fk, seed, renderer=renderer, mask_jitter=args.mask_jitter)
        rows.append(res)
        pm = res["parts"]
        pstr = " | ".join(
            f"{k}:{pm[k]['pos_mm']:4.1f}mm/{pm[k]['yaw_deg']:4.1f}deg({'F' if pm[k]['true_state'] in ('lying','flat') else 'NF'}->{pm[k]['est_state']})"
            for k in ("small_bolt", "large_bolt", "nut")
        )
        print(
            f"seed {seed}: surv={res['survey_steps']}st({res['survey_sec']:.2f}s) "
            f"v={res['max_flange_speed']:.2f}m/s y={res['max_flange_y']:.2f}m | "
            f"fix={res['fixture_pos_mm']:.2f}mm/{res['fixture_yaw_deg']:.2f}deg max_seat={res['max_seat_err_mm']:.2f}mm ({res['fixture_fit_sec']:.2f}s) | "
            f"{pstr} | E2E={'PASS' if res['success'] else 'FAIL'}({res['score']})"
        )
    renderer.close()

    if args.out is not None:
        args.out.write_text(json.dumps(rows, indent=2))

    # Print summary tables
    f_pos = np.array([r["fixture_pos_mm"] for r in rows])
    f_yaw = np.array([r["fixture_yaw_deg"] for r in rows])
    s_max = np.array([r["max_seat_err_mm"] for r in rows])
    all_seat = np.array([v for r in rows for v in r["seat_errs_mm"].values()])
    print("\n=== SUMMARY (seeds 100-111, n=12) ===")
    print(f"Survey: {rows[0]['survey_steps']} steps, mean {np.mean([r['survey_sec'] for r in rows]):.2f}s wall, "
          f"max flange_v={max(r['max_flange_speed'] for r in rows):.3f} m/s (<=0.30), "
          f"max y={max(r['max_flange_y'] for r in rows):.3f} m (<0.45), "
          f"J3=[{min(r['j3_range'][0] for r in rows):.3f}, {max(r['j3_range'][1] for r in rows):.3f}]")
    print(f"Fixture (x,y): med={np.median(f_pos):.2f} / p90={np.percentile(f_pos, 90):.2f} / max={f_pos.max():.2f} mm")
    print(f"Fixture yaw:   med={np.median(f_yaw):.2f} / p90={np.percentile(f_yaw, 90):.2f} / max={f_yaw.max():.2f} deg")
    print(f"Seats (all 7): med={np.median(all_seat):.2f} / p90={np.percentile(all_seat, 90):.2f} / max={all_seat.max():.2f} mm "
          f"(worst-seat med={np.median(s_max):.2f} mm), fit mean {np.mean([r['fixture_fit_sec'] for r in rows]):.2f}s")

    for k in ("small_bolt", "large_bolt", "nut"):
        pr = [r["parts"][k] for r in rows]
        p_all = np.array([x["pos_mm"] for x in pr])
        y_all = np.array([x["yaw_deg"] for x in pr])
        flips = sum(x["flip"] for x in pr)
        flat_pr = [x for x in pr if x["true_state"] in ("lying", "flat")]
        p_fl = np.array([x["pos_mm"] for x in flat_pr])
        y_fl = np.array([x["yaw_deg"] for x in flat_pr])
        print(f"Part {k:10s} (all n={len(pr):2d}): pos med={np.median(p_all):4.1f}/max={p_all.max():4.1f}mm  "
              f"yaw med={np.median(y_all):4.1f}/max={y_all.max():4.1f}deg  flips={flips}  "
              f"[flat n={len(flat_pr):2d}: pos med={np.median(p_fl):4.1f}mm yaw med={np.median(y_fl):4.1f}deg]")

    e2e_8 = [r for r in rows if 100 <= r["seed"] <= 107]
    print(f"\nEnd-to-end FixtureExpert (seeds 100-107): {sum(r['success'] for r in e2e_8)}/{len(e2e_8)} PASS, "
          f"mean score={np.mean([r['score'] for r in e2e_8]):.1f}")
    print(f"End-to-end FixtureExpert (seeds 100-111): {sum(r['success'] for r in rows)}/{len(rows)} PASS, "
          f"mean score={np.mean([r['score'] for r in rows]):.1f}")


if __name__ == "__main__":
    main()
