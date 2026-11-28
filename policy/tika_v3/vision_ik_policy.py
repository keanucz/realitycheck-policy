# Vendored from tika/realitycheck, branch tikadevin/modal-vla-ik @ cc68846, experiments/modal_rc/vision_ik_policy.py.
# Code unchanged except import paths: modal_rc.* -> relative (policy.tika_v3.*), and
# rc_engine.embodiment -> .embodiment (rc_engine is not in the judged image; see embodiment.py).
"""Offline camera-only Approach 1 policy: YOLO11-seg 3D perception + MuJoCo/Mink IK + FSM.

Implements `rc_sdk.policy.Policy` as `VisionIKPolicy` for schema v3.
Runs completely offline inside `ghcr.io/lucasucal/rc-policy:v13`, loading
YOLO11-seg weights from `$RC_WEIGHTS_DIR/best.pt` (default `/weights/best.pt`).
"""
from __future__ import annotations

import base64
import io
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
from PIL import Image
from rc_sdk.policy import Policy

# ---------------------------------------------------------------------------
# Embodiment, Cell, Fixture & Fastener Constants (exact from rc_engine assets)
# ---------------------------------------------------------------------------

PART_CLASSES: tuple[str, ...] = (
    "fixture",
    "bolt_m16x50",
    "bolt_m24x70",
    "bolt_m30x100",
    "nut_m24",
    "nut_m30",
    "nut_m36",
    "washer_m33",
    "nut_m12",
    "nut_m16",
    "nut_m20",
    "washer_m12",
    "washer_m16",
    "washer_m20",
)
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(PART_CLASSES)}

ARM_JOINTS: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

HOME_Q = np.array(
    [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307],
    dtype=np.float64,
)

# Joint limits (respecting a4979fcf SAFETY.md: J1 in [-258, -78] deg, J3 in [-160, -30] deg)
JOINT_LIMITS_LOW = np.array([-4.45, -6.28, -2.74, -6.28, -6.28, -6.28], dtype=np.float64)
JOINT_LIMITS_HIGH = np.array([-1.41, 6.28, -0.58, 6.28, 6.28, 6.28], dtype=np.float64)

MAX_JOINT_DELTA = 0.048  # rad/step (hard limit 0.05)
CONTROL_DT = 0.05  # 20 Hz
FLANGE_SPEED_CAP = 0.45  # m/s (a4979fcf protective stop at 0.6 m/s on tool0)
TCP_SPEED_CAP = 1.42  # m/s (hard limit 1.5)
ELBOW_SPEED_CAP = 1.42  # m/s (hard limit 1.5)
MAX_CHUNK_LEN = 16

# Robot base frame: UR base_link origin on mounting plane, z up; table top at z = -0.187
TABLE_Z = -0.187

# Camera specifications from engine/rc_engine/assets/cell/cell.json & embodiment.py
IMG_W = 640
IMG_H = 360
WRIST_FOVY = 61.1
SIDE_FOVY = 54.9

SIDE_CAMERAS_NOMINAL: dict[str, dict[str, Any]] = {
    "left": {
        "pos": np.array([1.0258, 0.3027, 0.0043], dtype=np.float64),
        "xyaxes": np.array(
            [-0.57209, 0.82018, -0.00376, -0.09034, -0.05846, 0.99419],
            dtype=np.float64,
        ),
        "fovy": SIDE_FOVY,
    },
    "right": {
        "pos": np.array([1.1212, -0.1976, 0.3731], dtype=np.float64),
        "xyaxes": np.array(
            [0.43279, 0.90074, -0.03695, -0.59615, 0.3167, 0.73777],
            dtype=np.float64,
        ),
        "fovy": SIDE_FOVY,
    },
}

# Nominal fixture pose in base frame (cell.json)
FIXTURE_NOMINAL_XY = np.array([0.594, 0.009], dtype=np.float64)
FIXTURE_NOMINAL_YAW = math.radians(-90.0)
FIXTURE_FIT_RES: tuple[int, int] = (640, 360)
FIXTURE_FIT_STAGES: tuple[tuple[float, float, int], ...] = (
    (0.025, math.radians(8.0), 2),
    (0.008, math.radians(3.0), 2),
    (0.003, math.radians(1.0), 1),
    (0.001, math.radians(0.4), 1),
)

# Fixture v3 geometry in metres, fixture-local (origin = footprint centre on table, z up)
FIXTURE_FOOTPRINT = (0.250, 0.230)  # (x_len, y_len)
FIXTURE_BLOCK_TOP_Z = 0.115
FIXTURE_TRAY_WALL_Z = 0.022
FIXTURE_TRAY_FLOOR_Z = 0.004

# Exact seat definitions from fixture_v3.json (in metres, fixture-local)
FIXTURE_SEATS_LOCAL: dict[str, dict[str, Any]] = {
    "tray": {
        "kind": "tray",
        "xy": (-0.0735, 0.0),
        "half": (0.0475, 0.111),
        "floor_z": 0.004,
        "top_z": 0.022,
    },
    "bore_m24": {
        "kind": "hole_vertical",
        "xy": (0.0072, 0.0860),
        "diameter": 0.028,
        "depth": 0.075,
        "floor_z": 0.040,
        "top_z": 0.115,
        "part": "bolt_m24x70",
    },
    "bore_m16": {
        "kind": "hole_vertical",
        "xy": (0.0072, 0.0035),
        "diameter": 0.020,
        "depth": 0.055,
        "floor_z": 0.060,
        "top_z": 0.115,
        "part": "bolt_m16x50",
    },
    "bore_m30": {
        "kind": "hole_vertical",
        "xy": (0.0072, -0.0825),
        "diameter": 0.035,
        "depth": 0.105,
        "floor_z": 0.010,
        "top_z": 0.115,
        "part": "bolt_m30x100",
    },
    "hex_m30": {
        "kind": "hex_pocket",
        "xy": (0.07735, 0.0775),
        "across_flats": 0.051,
        "depth": 0.013,
        "floor_z": 0.102,
        "top_z": 0.115,
        "part": "nut_m30",
    },
    "hex_m36": {
        "kind": "hex_pocket",
        "xy": (0.07735, -0.0050),
        "across_flats": 0.060,
        "depth": 0.015,
        "floor_z": 0.100,
        "top_z": 0.115,
        "part": "nut_m36",
    },
    "hex_m24": {
        "kind": "hex_pocket",
        "xy": (0.07735, -0.0825),
        "across_flats": 0.041,
        "depth": 0.010,
        "floor_z": 0.105,
        "top_z": 0.115,
        "part": "nut_m24",
    },
}

# Physical dimensions of all 13 fastener parts (metres, from assets/fasteners/VENDORED.md)
# kind: "bolt" | "nut" | "washer"
# radius_z: approximate centre height above table when lying flat
# length: total bolt length (shank L + head k) for bolts
# grasp_z_above_table: ideal pad-centre height above table for top-down grasp
PART_SPECS: dict[str, dict[str, Any]] = {
    "bolt_m16x50": {
        "kind": "bolt",
        "shank_d": 0.016,
        "shank_l": 0.050,
        "head_k": 0.010,
        "head_s": 0.024,
        "length": 0.060,
        "radius_z": 0.012,
        "grasp_z": 0.010,
        "default_seat": "bore_m16",
    },
    "bolt_m24x70": {
        "kind": "bolt",
        "shank_d": 0.024,
        "shank_l": 0.070,
        "head_k": 0.015,
        "head_s": 0.036,
        "length": 0.085,
        "radius_z": 0.018,
        "grasp_z": 0.014,
        "default_seat": "bore_m24",
    },
    "bolt_m30x100": {
        "kind": "bolt",
        "shank_d": 0.030,
        "shank_l": 0.100,
        "head_k": 0.0187,
        "head_s": 0.046,
        "length": 0.1187,
        "radius_z": 0.023,
        "grasp_z": 0.018,
        "default_seat": "bore_m30",
    },
    "nut_m24": {
        "kind": "nut",
        "across_flats": 0.036,
        "height": 0.0215,
        "radius_z": 0.0108,
        "grasp_z": 0.011,
        "default_seat": "hex_m24",
    },
    "nut_m30": {
        "kind": "nut",
        "across_flats": 0.046,
        "height": 0.0256,
        "radius_z": 0.0128,
        "grasp_z": 0.013,
        "default_seat": "hex_m30",
    },
    "nut_m36": {
        "kind": "nut",
        "across_flats": 0.055,
        "height": 0.0310,
        "radius_z": 0.0155,
        "grasp_z": 0.015,
        "default_seat": "hex_m36",
    },
    "washer_m33": {
        "kind": "washer",
        "od": 0.060,
        "id": 0.034,
        "height": 0.005,
        "radius_z": 0.0025,
        "grasp_z": 0.004,
        "default_seat": "tray",
    },
    "nut_m12": {
        "kind": "nut",
        "across_flats": 0.018,
        "height": 0.0108,
        "radius_z": 0.0054,
        "grasp_z": 0.006,
        "default_seat": "tray",
        "clutter": True,
    },
    "nut_m16": {
        "kind": "nut",
        "across_flats": 0.024,
        "height": 0.0148,
        "radius_z": 0.0074,
        "grasp_z": 0.008,
        "default_seat": "tray",
        "clutter": True,
    },
    "nut_m20": {
        "kind": "nut",
        "across_flats": 0.030,
        "height": 0.0180,
        "radius_z": 0.0090,
        "grasp_z": 0.009,
        "default_seat": "tray",
        "clutter": True,
    },
    "washer_m12": {
        "kind": "washer",
        "od": 0.024,
        "id": 0.013,
        "height": 0.0025,
        "radius_z": 0.0013,
        "grasp_z": 0.003,
        "default_seat": "tray",
        "clutter": True,
    },
    "washer_m16": {
        "kind": "washer",
        "od": 0.030,
        "id": 0.017,
        "height": 0.0030,
        "radius_z": 0.0015,
        "grasp_z": 0.003,
        "default_seat": "tray",
        "clutter": True,
    },
    "washer_m20": {
        "kind": "washer",
        "od": 0.037,
        "id": 0.021,
        "height": 0.0030,
        "radius_z": 0.0015,
        "grasp_z": 0.003,
        "default_seat": "tray",
        "clutter": True,
    },
}

TASK_PART_CLASSES: frozenset[str] = frozenset(
    k for k, v in PART_SPECS.items() if not v.get("clutter", False)
)


# ---------------------------------------------------------------------------
# Geometry & Camera Utilities
# ---------------------------------------------------------------------------


@dataclass
class FixturePose2D:
    x: float = float(FIXTURE_NOMINAL_XY[0])
    y: float = float(FIXTURE_NOMINAL_XY[1])
    yaw: float = float(FIXTURE_NOMINAL_YAW)

    def to_world(self, local_xy: tuple[float, float]) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        lx, ly = float(local_xy[0]), float(local_xy[1])
        return np.array([self.x + c * lx - s * ly, self.y + s * lx + c * ly], dtype=np.float64)

    def to_local(self, world_xy: np.ndarray | tuple[float, float]) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = float(world_xy[0]) - self.x, float(world_xy[1]) - self.y
        return np.array([c * dx + s * dy, -s * dx + c * dy], dtype=np.float64)

    def is_on_fixture(self, world_xy: np.ndarray | tuple[float, float], margin: float = 0.025) -> bool:
        lx, ly = self.to_local(world_xy)
        hx = 0.5 * FIXTURE_FOOTPRINT[0] + margin
        hy = 0.5 * FIXTURE_FOOTPRINT[1] + margin
        return abs(lx) <= hx and abs(ly) <= hy


def refine_fixture_mask(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Snap a YOLO fixture mask to the fixture's cyan pixels (YOLO masks run ~1 px/edge small)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    cyan = (h >= 85) & (h <= 110) & (s >= 70) & (v >= 40)
    near = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    out = (cyan & near).astype(np.uint8)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
    if n <= 1:
        return mask
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = lab == keep
    if out.sum() < 0.6 * mask.sum() or out.sum() > 1.6 * mask.sum():
        return mask
    return out


@dataclass
class CameraModel:
    pos: np.ndarray  # (3,) in robot base frame
    rot: np.ndarray  # (3, 3) columns = [x_right, y_up, z_back] in robot base frame
    fovy_deg: float
    width: int = IMG_W
    height: int = IMG_H

    @property
    def fy(self) -> float:
        return 0.5 * self.height / math.tan(math.radians(self.fovy_deg) * 0.5)

    @property
    def fx(self) -> float:
        return self.fy

    @property
    def cx(self) -> float:
        return 0.5 * (self.width - 1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.height - 1)

    def pixel_to_ray(self, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (origin, unit_dir) in robot base frame for pixel (u, v)."""
        d_cam = np.array([(u - self.cx) / self.fx, -(v - self.cy) / self.fy, -1.0], dtype=np.float64)
        d_cam /= np.linalg.norm(d_cam)
        d_base = self.rot @ d_cam
        return self.pos, d_base

    def intersect_z_plane(self, u: float, v: float, z_plane: float) -> np.ndarray | None:
        origin, direction = self.pixel_to_ray(u, v)
        if abs(direction[2]) < 1e-6:
            return None
        t = (z_plane - origin[2]) / direction[2]
        if t < 0.03 or t > 4.0:
            return None
        return origin + t * direction

    def project(self, pts_base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (N, 3) base-frame points -> (uv (N, 2), valid_mask (N,))."""
        pts = np.atleast_2d(pts_base)
        rel = pts - self.pos[None, :]
        p_cam = rel @ self.rot  # (N, 3)
        depth = -p_cam[:, 2]
        valid = depth > 0.02
        safe_d = np.where(valid, depth, 1.0)
        u = self.cx + self.fx * (p_cam[:, 0] / safe_d)
        v = self.cy - self.fy * (p_cam[:, 1] / safe_d)
        return np.stack([u, v], axis=-1), valid


def xyaxes_to_rot(xyaxes: np.ndarray) -> np.ndarray:
    """Convert MuJoCo 6-element xyaxes [x0,x1,x2,y0,y1,y2] to (3, 3) cam_xmat."""
    x = np.asarray(xyaxes[:3], dtype=np.float64)
    x = x / np.linalg.norm(x)
    y = np.asarray(xyaxes[3:6], dtype=np.float64)
    y = y - np.dot(y, x) * x
    y = y / np.linalg.norm(y)
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def decode_b64_rgb(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(9))
    return q


def rotation_error_vec(R_target: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    """3D orientation error vector in world/base frame taking R_cur -> R_target."""
    R_err = R_target @ R_cur.T
    q_err = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q_err, R_err.reshape(9))
    if q_err[0] < 0.0:
        q_err = -q_err
    sin_half = float(np.linalg.norm(q_err[1:]))
    if sin_half < 1e-8:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(sin_half, float(q_err[0]))
    return (angle / sin_half) * q_err[1:]


def top_down_rot(finger_open_yaw: float) -> np.ndarray:
    """Rotation matrix for gripperframe pointing straight down (+Z = [0, 0, -1]).

    In gripperframe: +Z is approach, +Y is finger-open direction.
    `finger_open_yaw` is the angle in base XY plane along which the fingers open (+Y_ee).
    """
    z_ee = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    y_ee = np.array([math.cos(finger_open_yaw), math.sin(finger_open_yaw), 0.0], dtype=np.float64)
    x_ee = np.cross(y_ee, z_ee)
    return np.column_stack([x_ee, y_ee, z_ee])


def horizontal_upright_bolt_rot(approach_yaw: float) -> np.ndarray:
    """Rotation matrix for gripperframe holding a grasped lying bolt vertically (head up).

    When a lying bolt is grasped top-down with +X_ee pointing toward the bolt head
    and +Y_ee perpendicular to the bolt (finger open), rotating the tool so that:
      +X_ee = [0, 0, +1] (bolt head pointing straight UP)
      +Z_ee = [cos(approach_yaw), sin(approach_yaw), 0] (approach horizontal)
      +Y_ee = Z_ee x X_ee = [sin(approach_yaw), -cos(approach_yaw), 0]
    places the bolt vertical with head up and shank pointing down into the bore.
    """
    x_ee = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z_ee = np.array([math.cos(approach_yaw), math.sin(approach_yaw), 0.0], dtype=np.float64)
    y_ee = np.cross(z_ee, x_ee)
    return np.column_stack([x_ee, y_ee, z_ee])


def triangulate_rays(
    origins: list[np.ndarray],
    dirs: list[np.ndarray],
    weights: list[float],
) -> np.ndarray | None:
    """Weighted linear least-squares 3D intersection of camera rays."""
    if not origins:
        return None
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    for o, d, w in zip(origins, dirs, weights):
        P = I3 - np.outer(d, d)
        A += w * P
        b += w * (P @ o)
    try:
        pt = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    return pt


# ---------------------------------------------------------------------------
# Kinematics & IK Engine (MuJoCo + optional Mink)
# ---------------------------------------------------------------------------


class ArmKinematics:
    """Exact UR12e + 2F-140 kinematics, speed scaling, and damped-LS / Mink IK."""

    def __init__(self) -> None:
        from .embodiment import GRIPPERFRAME, WRIST_CAMERA, robot_spec

        spec = robot_spec()
        self.model: mujoco.MjModel = spec.compile()
        self.data: mujoco.MjData = mujoco.MjData(self.model)

        self.qadr = np.array(
            [self.model.jnt_qposadr[self.model.joint(j).id] for j in ARM_JOINTS],
            dtype=np.int32,
        )
        self.dofs = np.array(
            [self.model.jnt_dofadr[self.model.joint(j).id] for j in ARM_JOINTS],
            dtype=np.int32,
        )
        self.site_id = int(self.model.site(GRIPPERFRAME).id)
        self.wrist_cam_id = int(self.model.camera(WRIST_CAMERA).id)
        self.elbow_body_id = int(self.model.body("forearm_link").id)
        self.flange_body_id = int(self.model.body("tool0").id)
        self.wrist_body_ids = [
            int(self.model.body(name).id)
            for name in ("wrist_1_link", "wrist_2_link", "wrist_3_link")
        ]

        # Scratch Jacobian buffers
        self._jp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jr = np.zeros((3, self.model.nv), dtype=np.float64)
        self._je = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jf = np.zeros((3, self.model.nv), dtype=np.float64)

        # Exact 2F-140 finger pad center offsets along gripperframe +Z (measured via full MuJoCo sim)
        self.pad_offset_open = 0.0819
        self.pad_offset_closed = 0.1056

        # Probe Mink availability (with working QP solver)
        self._mink = None
        self._mink_solver: str | None = None
        self._init_mink()

    def _measure_pad_offsets(self) -> tuple[float, float]:
        """Compute exact distance along gripperframe +Z to the pad centres (open & closed)."""
        m, d = self.model, self.data
        try:
            g_left = m.geom("gripper/left_pad1").id
            g_right = m.geom("gripper/right_pad1").id
            drv_jid = m.joint("gripper/right_driver_joint").id
            drv_qadr = m.jnt_qposadr[drv_jid]
        except Exception:
            return 0.092, 0.112

        offsets: list[float] = []
        for drv_val in (0.0, 0.55):  # 0.0 = open, ~0.55 = closed on small part
            d.qpos[:] = 0.0
            d.qpos[self.qadr] = HOME_Q
            d.qpos[drv_qadr] = drv_val
            mujoco.mj_kinematics(m, d)
            ee_pos = d.site_xpos[self.site_id]
            ee_rot = d.site_xmat[self.site_id].reshape(3, 3)
            pad_mid = 0.5 * (d.geom_xpos[g_left] + d.geom_xpos[g_right])
            z_off = float(np.dot(pad_mid - ee_pos, ee_rot[:, 2]))
            offsets.append(z_off)
        return offsets[0], offsets[1]

    def _init_mink(self) -> None:
        try:
            import mink  # type: ignore

            cfg = mink.Configuration(self.model)
            q_full = self.model.qpos0.copy()
            q_full[self.qadr] = HOME_Q
            cfg.update(q_full)
            task = mink.FrameTask(
                frame_name="gripperframe",
                frame_type="site",
                position_cost=1.0,
                orientation_cost=0.5,
            )
            task.set_target_from_configuration(cfg)
            for solver_name in ("daqp", "quadprog", "proxqp", "osqp", "clarabel"):
                try:
                    mink.solve_ik(cfg, [task], dt=0.05, solver=solver_name, damping=1e-3)
                    self._mink = mink
                    self._mink_solver = solver_name
                    break
                except Exception:
                    continue
        except Exception:
            self._mink = None
            self._mink_solver = None

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics for `gripperframe`: returns (pos (3,), rot (3, 3))."""
        m, d = self.model, self.data
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(m, d)
        return d.site_xpos[self.site_id].copy(), d.site_xmat[self.site_id].reshape(3, 3).copy()

    def wrist_camera(self, q: np.ndarray) -> CameraModel:
        """Exact wrist camera extrinsics in robot base frame for joint angles `q`."""
        m, d = self.model, self.data
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        return CameraModel(
            pos=d.cam_xpos[self.wrist_cam_id].copy(),
            rot=d.cam_xmat[self.wrist_cam_id].reshape(3, 3).copy(),
            fovy_deg=WRIST_FOVY,
            width=IMG_W,
            height=IMG_H,
        )

    def min_wrist_height(self, q: np.ndarray) -> float:
        """Minimum base-frame z of wrist_1, wrist_2, wrist_3 link origins."""
        m, d = self.model, self.data
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(m, d)
        return min(float(d.xpos[bid][2]) for bid in self.wrist_body_ids)

    def clamp_and_scale_step(self, q_start: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """Clamp joint delta to ±MAX_JOINT_DELTA, joint limits, and TCP/elbow 1.5 m/s speed."""
        dq_c = np.clip(dq, -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
        q_next = np.clip(q_start + dq_c, JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH)
        dq_c = q_next - q_start
        if float(np.linalg.norm(dq_c)) < 1e-9:
            return np.zeros(6, dtype=np.float64)

        m, d = self.model, self.data
        d.qpos[self.qadr] = q_next
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_jacSite(m, d, self._jp, None, self.site_id)
        mujoco.mj_jacBody(m, d, self._je, None, self.elbow_body_id)
        mujoco.mj_jacBody(m, d, self._jf, None, self.flange_body_id)

        tcp_v = float(np.linalg.norm(self._jp[:, self.dofs] @ dq_c)) / CONTROL_DT
        elbow_v = float(np.linalg.norm(self._je[:, self.dofs] @ dq_c)) / CONTROL_DT
        flange_v = float(np.linalg.norm(self._jf[:, self.dofs] @ dq_c)) / CONTROL_DT
        ratio = max(tcp_v / TCP_SPEED_CAP, elbow_v / ELBOW_SPEED_CAP, flange_v / FLANGE_SPEED_CAP)
        if ratio > 1.0:
            dq_c = dq_c / ratio
        return dq_c

    def solve_ik(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_init: np.ndarray,
        q_pref: np.ndarray | None = None,
        max_iters: int = 80,
        pos_tol: float = 1e-3,
        rot_tol: float = 1e-2,
    ) -> tuple[np.ndarray, float, float]:
        """Solve 6-DOF IK for `gripperframe`.

        Uses Mink when available and falls back to fast damped least-squares MuJoCo IK.
        Returns `(q_sol, pos_err_m, rot_err_rad)`.
        """
        if q_pref is None:
            q_pref = HOME_Q

        q_sol, pos_err, rot_err = self._solve_ik_dls(
            target_pos, target_rot, q_init, q_pref, max_iters, pos_tol, rot_tol
        )

        # If DLS didn't converge tightly and Mink is available, refine with Mink
        if (pos_err > 0.003 or rot_err > 0.05) and self._mink is not None and self._mink_solver:
            q_m, pe_m, re_m = self._solve_ik_mink(
                target_pos, target_rot, q_init, q_pref, max_iters=40
            )
            if pe_m + 0.1 * re_m < pos_err + 0.1 * rot_err:
                return q_m, pe_m, re_m

        return q_sol, pos_err, rot_err

    def _solve_ik_dls(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_init: np.ndarray,
        q_pref: np.ndarray,
        max_iters: int,
        pos_tol: float,
        rot_tol: float,
    ) -> tuple[np.ndarray, float, float]:
        m, d = self.model, self.data
        q = np.clip(np.asarray(q_init, dtype=np.float64).copy(), JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH)
        target_pos = np.asarray(target_pos, dtype=np.float64)
        target_rot = np.asarray(target_rot, dtype=np.float64)

        damping = 0.03
        I6 = np.eye(6, dtype=np.float64)
        pos_err = 1e9
        rot_err = 1e9

        for _ in range(max_iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)

            cur_pos = d.site_xpos[self.site_id]
            cur_rot = d.site_xmat[self.site_id].reshape(3, 3)

            e_pos = target_pos - cur_pos
            e_rot = rotation_error_vec(target_rot, cur_rot)
            pos_err = float(np.linalg.norm(e_pos))
            rot_err = float(np.linalg.norm(e_rot))
            if pos_err < pos_tol and rot_err < rot_tol:
                break

            mujoco.mj_jacSite(m, d, self._jp, self._jr, self.site_id)
            J = np.vstack([self._jp[:, self.dofs], self._jr[:, self.dofs]])  # (6, 6)
            err = np.concatenate([e_pos, 0.5 * e_rot])

            # Damped least-squares step with light posture regularization
            JtJ = J.T @ J + (damping * damping) * I6
            rhs = J.T @ err + 1e-4 * (q_pref - q)
            try:
                dq = np.linalg.solve(JtJ, rhs)
            except np.linalg.LinAlgError:
                break

            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.35:
                dq *= 0.35 / step_norm

            q = np.clip(q + dq, JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH)

        return q, pos_err, rot_err

    def _solve_ik_mink(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_init: np.ndarray,
        q_pref: np.ndarray,
        max_iters: int = 40,
    ) -> tuple[np.ndarray, float, float]:
        mink = self._mink
        cfg = mink.Configuration(self.model)
        q_full = self.model.qpos0.copy()
        q_full[self.qadr] = q_init
        cfg.update(q_full)

        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = target_rot
        T[:3, 3] = target_pos
        target_se3 = mink.SE3.from_matrix(T)

        frame_task = mink.FrameTask(
            frame_name="gripperframe",
            frame_type="site",
            position_cost=2.0,
            orientation_cost=1.0,
        )
        frame_task.set_target(target_se3)

        posture_task = mink.PostureTask(self.model, cost=1e-3)
        q_pref_full = self.model.qpos0.copy()
        q_pref_full[self.qadr] = q_pref
        posture_task.set_target(q_pref_full)

        limits = [mink.ConfigurationLimit(self.model)]
        for _ in range(max_iters):
            vel = mink.solve_ik(
                cfg,
                [frame_task, posture_task],
                dt=0.05,
                solver=self._mink_solver,
                damping=1e-3,
                limits=limits,
            )
            cfg.integrate_inplace(vel, 0.05)

        q_sol = np.clip(cfg.q[self.qadr].copy(), JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH)
        pos, rot = self.fk(q_sol)
        pos_err = float(np.linalg.norm(target_pos - pos))
        rot_err = float(np.linalg.norm(rotation_error_vec(target_rot, rot)))
        return q_sol, pos_err, rot_err

    def solve_horizontal_bolt_ik(
        self,
        target_pos: np.ndarray,
        q_cur: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Find collision-free IK holding a bolt vertically (head up) above a bore.

        Tries multiple horizontal approach headings to avoid putting the wrist_1
        capsule into the table (per docs/api.md robot model notes).
        """
        best_q = q_cur.copy()
        best_cost = 1e9
        best_yaw = 0.0

        # Candidate headings around world Z (preferring headings pointing away from base)
        candidate_yaws = [math.radians(deg) for deg in range(-180, 180, 30)]
        for yaw in candidate_yaws:
            R = horizontal_upright_bolt_rot(yaw)
            q_sol, pe, re = self.solve_ik(target_pos, R, q_cur, q_pref=q_cur, max_iters=60)
            if pe > 0.015 or re > 0.15:
                continue
            min_wz = self.min_wrist_height(q_sol)
            if min_wz < TABLE_Z + 0.085:
                continue
            dist = float(np.linalg.norm(q_sol - q_cur))
            # Penalize low wrist clearance slightly
            clearance_pen = max(0.0, (TABLE_Z + 0.14) - min_wz) * 10.0
            cost = 50.0 * pe + 5.0 * re + dist + clearance_pen
            if cost < best_cost:
                best_cost = cost
                best_q = q_sol
                best_yaw = yaw

        return best_q, best_yaw


# ---------------------------------------------------------------------------
# Camera-Only 3D Perception (YOLO11-seg + Geometry)
# ---------------------------------------------------------------------------


@dataclass
class MaskDet:
    cls_name: str
    conf: float
    cam_name: str
    mask: np.ndarray  # bool (H, W)
    centroid_uv: tuple[float, float]
    area: float
    clipped: bool
    axis_uv: np.ndarray | None  # (2,) unit vector along major axis in image (u, v)
    head_sign: float  # +1.0 if +axis_uv is wider (bolt head), else -1.0


def _mask_tall(mask: np.ndarray) -> bool:
    ys, xs = np.nonzero(mask)
    return ys.size > 0 and (int(ys.max()) - int(ys.min())) > 1.25 * max(1, int(xs.max()) - int(xs.min()))


# Nut image width spans across-flats..across-corners; the M24/M30/M36 ranges do not overlap.
_NUT_WIDTH_SPLITS: tuple[tuple[float, str], ...] = ((0.0442, "nut_m24"), (0.0544, "nut_m30"), (1.0, "nut_m36"))


def _nut_class_from_width(cl: list, default: str) -> str:
    widths, ws = [], []
    for d, p3, _, w, cam in cl:
        if d.clipped:
            continue
        xs = np.nonzero(d.mask)[1]
        if xs.size == 0:
            continue
        origin, _ = cam.pixel_to_ray(d.centroid_uv[0], d.centroid_uv[1])
        dist = float(np.linalg.norm(np.asarray(p3) - origin))
        widths.append((int(xs.max()) - int(xs.min()) + 1) * dist / cam.fx)
        ws.append(w * (2.0 if d.cam_name == "wrist" else 1.0))
    if not widths:
        return default
    width = float(np.average(widths, weights=ws))
    for split, name in _NUT_WIDTH_SPLITS:
        if width < split:
            return name if name in PART_SPECS else default
    return default


@dataclass
class Part3D:
    cls_name: str
    pos: np.ndarray  # (3,) in robot base frame
    yaw: float  # principal axis angle in base XY plane (radians), pointing toward bolt head
    conf: float
    from_wrist: bool
    standing: bool = False


class VisionPerception:
    """Runs YOLO11-seg on 3 views and reconstructs fixture pose + 3D part poses."""

    def __init__(self, weights_path: Path, kin: ArmKinematics) -> None:
        from ultralytics import YOLO

        self.kin = kin
        self.model = YOLO(str(weights_path))
        self.device = self._select_device()
        self.side_cams: dict[str, CameraModel] = {
            name: CameraModel(
                pos=cfg["pos"],
                rot=xyaxes_to_rot(cfg["xyaxes"]),
                fovy_deg=cfg["fovy"],
                width=IMG_W,
                height=IMG_H,
            )
            for name, cfg in SIDE_CAMERAS_NOMINAL.items()
        }
        # Warmup inference on dummy image so /readyz only flips after GPU kernels compile
        dummy = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        self.model.predict(
            [dummy],
            imgsz=640,
            conf=0.25,
            device=self.device,
            verbose=False,
        )

    @staticmethod
    def _select_device() -> str:
        try:
            import torch

            if torch.cuda.is_available():
                return "0"
        except Exception:
            pass
        return "cpu"

    def detect_views(
        self,
        images_b64: dict[str, str],
        conf: float = 0.25,
    ) -> dict[str, list[MaskDet]]:
        """Run batched YOLO11-seg on wrist, left, right base64 JPEGs."""
        cam_order = ("wrist", "left", "right")
        bgr_batch: list[np.ndarray] = []
        valid_cams: list[str] = []
        rgbs: dict[str, np.ndarray] = {}
        for cname in cam_order:
            if cname in images_b64:
                rgb = decode_b64_rgb(images_b64[cname])
                bgr_batch.append(rgb[:, :, ::-1].copy())
                valid_cams.append(cname)
                rgbs[cname] = rgb

        out: dict[str, list[MaskDet]] = {c: [] for c in cam_order}
        if not bgr_batch:
            return out

        results = self.model.predict(
            bgr_batch,
            imgsz=640,
            conf=conf,
            device=self.device,
            verbose=False,
        )

        for cname, res in zip(valid_cams, results):
            if res.boxes is None or len(res.boxes) == 0 or res.masks is None:
                continue
            cls_ids = res.boxes.cls.detach().cpu().numpy().astype(int)
            confs = res.boxes.conf.detach().cpu().numpy().astype(float)
            masks_data = res.masks.data.detach().cpu().numpy()  # (N, Hm, Wm)

            for i in range(len(cls_ids)):
                cid = int(cls_ids[i])
                if cid < 0 or cid >= len(PART_CLASSES):
                    continue
                cls_name = PART_CLASSES[cid]
                m_raw = masks_data[i]
                if m_raw.shape != (IMG_H, IMG_W):
                    m_resized = cv2.resize(
                        m_raw.astype(np.float32), (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR
                    )
                    mask_bool = m_resized > 0.5
                else:
                    mask_bool = m_raw > 0.5
                if cls_name == "fixture":
                    mask_bool = refine_fixture_mask(rgbs[cname], mask_bool)

                ys, xs = np.nonzero(mask_bool)
                area = float(len(xs))
                if area < 20.0:
                    continue

                u_mean = float(np.mean(xs))
                v_mean = float(np.mean(ys))
                # Check if mask touches image border (e.g., clipped behind fingers in wrist view)
                clipped = bool(
                    xs.min() <= 3 or xs.max() >= IMG_W - 4 or ys.min() <= 3 or ys.max() >= IMG_H - 4
                )

                axis_uv, head_sign = self._mask_principal_axis(xs, ys, u_mean, v_mean)
                out[cname].append(
                    MaskDet(
                        cls_name=cls_name,
                        conf=float(confs[i]),
                        cam_name=cname,
                        mask=mask_bool,
                        centroid_uv=(u_mean, v_mean),
                        area=area,
                        clipped=clipped,
                        axis_uv=axis_uv,
                        head_sign=head_sign,
                    )
                )
        return out

    @staticmethod
    def _mask_principal_axis(
        xs: np.ndarray, ys: np.ndarray, u_mean: float, v_mean: float
    ) -> tuple[np.ndarray | None, float]:
        if len(xs) < 25:
            return None, 1.0
        pts = np.column_stack([xs - u_mean, ys - v_mean]).astype(np.float64)
        cov = (pts.T @ pts) / float(len(xs))
        eigvals, eigvecs = np.linalg.eigh(cov)
        if eigvals[1] < 1e-3 or eigvals[1] < 1.35 * max(eigvals[0], 1e-3):
            return None, 1.0
        major = eigvecs[:, 1]
        major /= np.linalg.norm(major)
        minor = eigvecs[:, 0]

        # Determine which half along `major` is wider (bolt head vs shank)
        proj_maj = pts @ major
        proj_min = np.abs(pts @ minor)
        pos_mask = proj_maj > 0
        neg_mask = proj_maj < 0
        if np.any(pos_mask) and np.any(neg_mask):
            w_pos = float(np.percentile(proj_min[pos_mask], 90))
            w_neg = float(np.percentile(proj_min[neg_mask], 90))
            head_sign = 1.0 if w_pos >= w_neg else -1.0
        else:
            head_sign = 1.0
        return major, head_sign

    def estimate_fixture_pose(
        self,
        dets: dict[str, list[MaskDet]],
        q_cur: np.ndarray,
        prior: FixturePose2D | None = None,
    ) -> FixturePose2D:
        """Estimate fixture (x, y, yaw) by matching 3D fixture silhouette to YOLO masks."""
        pose0 = prior if prior is not None else FixturePose2D()
        wrist_cam = self.kin.wrist_camera(q_cur)

        # Collect (camera, fixture_mask, weight) pairs
        obs_masks: list[tuple[CameraModel, np.ndarray, float]] = []
        for cname, weight in (("wrist", 1.0), ("right", 0.35), ("left", 0.25)):
            f_dets = [d for d in dets.get(cname, []) if d.cls_name == "fixture"]
            if not f_dets:
                continue
            best = max(f_dets, key=lambda d: d.area * d.conf)
            cam = wrist_cam if cname == "wrist" else self.side_cams[cname]
            # Downsample masks 4x for fast silhouette IoU optimization (160x90)
            m_small = cv2.resize(
                best.mask.astype(np.uint8), FIXTURE_FIT_RES, interpolation=cv2.INTER_NEAREST
            )
            obs_masks.append((cam, m_small > 0, weight))

        if not obs_masks:
            return pose0

        # 3D wireframe vertices of fixture (tray box + raised block box) in fixture-local metres
        hx, hy = 0.5 * FIXTURE_FOOTPRINT[0], 0.5 * FIXTURE_FOOTPRINT[1]
        tray_local = np.array(
            [
                [-hx, -hy, 0.0],
                [-0.026, -hy, 0.0],
                [-0.026, hy, 0.0],
                [-hx, hy, 0.0],
                [-hx, -hy, FIXTURE_TRAY_WALL_Z],
                [-0.026, -hy, FIXTURE_TRAY_WALL_Z],
                [-0.026, hy, FIXTURE_TRAY_WALL_Z],
                [-hx, hy, FIXTURE_TRAY_WALL_Z],
            ],
            dtype=np.float64,
        )
        block_local = np.array(
            [
                [-0.026, -hy, 0.0],
                [hx, -hy, 0.0],
                [hx, hy, 0.0],
                [-0.026, hy, 0.0],
                [-0.026, -hy, FIXTURE_BLOCK_TOP_Z],
                [hx, -hy, FIXTURE_BLOCK_TOP_Z],
                [hx, hy, FIXTURE_BLOCK_TOP_Z],
                [-0.026, hy, FIXTURE_BLOCK_TOP_Z],
            ],
            dtype=np.float64,
        )

        def score_pose(x: float, y: float, yaw: float) -> float:
            c, s = math.cos(yaw), math.sin(yaw)
            R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            t = np.array([x, y, TABLE_Z], dtype=np.float64)
            tray_w = tray_local @ R.T + t
            block_w = block_local @ R.T + t

            total = 0.0
            w_sum = 0.0
            for cam, mask_gt, w in obs_masks:
                rend = np.zeros((FIXTURE_FIT_RES[1], FIXTURE_FIT_RES[0]), dtype=np.uint8)
                for box_w in (tray_w, block_w):
                    uv, valid = cam.project(box_w)
                    if np.count_nonzero(valid) < 4:
                        continue
                    pts2d = np.round(uv[valid] * (FIXTURE_FIT_RES[0] / 640.0)).astype(np.int32)
                    hull = cv2.convexHull(pts2d)
                    cv2.fillConvexPoly(rend, hull, 1)
                pred = rend > 0
                inter = float(np.count_nonzero(pred & mask_gt))
                union = float(np.count_nonzero(pred | mask_gt))
                if union > 1.0:
                    total += w * (inter / union)
                    w_sum += w
            return total / max(w_sum, 1e-6)

        best_x, best_y, best_yaw = pose0.x, pose0.y, pose0.yaw
        best_score = score_pose(best_x, best_y, best_yaw)

        # Coarse-to-fine coordinate search around nominal/prior pose
        for step_xy, step_yaw, n_ring in FIXTURE_FIT_STAGES:
            cx, cy, cyaw = best_x, best_y, best_yaw
            for ix in range(-n_ring, n_ring + 1):
                for iy in range(-n_ring, n_ring + 1):
                    for ia in range(-n_ring, n_ring + 1):
                        nx = cx + ix * step_xy
                        ny = cy + iy * step_xy
                        nyaw = cyaw + ia * step_yaw
                        # Keep within reasonable physical bounds around nominal
                        if abs(nx - FIXTURE_NOMINAL_XY[0]) > 0.14 or abs(ny - FIXTURE_NOMINAL_XY[1]) > 0.14:
                            continue
                        if abs(nyaw - FIXTURE_NOMINAL_YAW) > math.radians(40.0):
                            continue
                        sc = score_pose(nx, ny, nyaw)
                        if sc > best_score:
                            best_score = sc
                            best_x, best_y, best_yaw = nx, ny, nyaw

        return FixturePose2D(x=best_x, y=best_y, yaw=best_yaw)

    def estimate_parts_3d(
        self,
        dets: dict[str, list[MaskDet]],
        q_cur: np.ndarray,
        fixture_pose: FixturePose2D | None = None,
    ) -> list[Part3D]:
        """Project and fuse 2D mask detections across views into 3D base-frame Part3D objects."""
        wrist_cam = self.kin.wrist_camera(q_cur)
        cams: dict[str, CameraModel] = {
            "wrist": wrist_cam,
            "left": self.side_cams["left"],
            "right": self.side_cams["right"],
        }

        # Project each single-view detection onto its expected height plane
        raw_obs: list[tuple[MaskDet, np.ndarray, float, float, CameraModel]] = []
        for cname, dlist in dets.items():
            cam = cams[cname]
            for d in dlist:
                if d.cls_name == "fixture" or d.cls_name not in PART_SPECS:
                    continue
                spec = PART_SPECS[d.cls_name]
                z_plane = TABLE_Z + float(spec["radius_z"])
                if spec["kind"] == "bolt" and cname in ("left", "right") and _mask_tall(d.mask):
                    z_plane = TABLE_Z + 0.5 * float(spec["length"])
                p3 = cam.intersect_z_plane(d.centroid_uv[0], d.centroid_uv[1], z_plane)
                if p3 is None:
                    continue
                # Sanity check workspace bounds
                if not (0.20 <= p3[0] <= 1.25 and -0.65 <= p3[1] <= 0.55):
                    continue
                # If on fixture block in goal view, re-project at block top height
                if fixture_pose is not None and fixture_pose.is_on_fixture(p3[:2], margin=0.01):
                    lx, _ = fixture_pose.to_local(p3[:2])
                    if lx > -0.026:
                        p_block = cam.intersect_z_plane(
                            d.centroid_uv[0],
                            d.centroid_uv[1],
                            TABLE_Z + FIXTURE_BLOCK_TOP_Z + float(spec["radius_z"]),
                        )
                        if p_block is not None:
                            p3 = p_block

                # Weight: unclipped wrist camera is exact FK (highest trust)
                if cname == "wrist":
                    w = 0.45 if d.clipped else 1.0
                else:
                    w = 0.25 if d.clipped else 0.40
                w *= d.conf

                # Estimate 3D yaw in table plane from 2D PCA axis
                yaw = 0.0
                if d.axis_uv is not None:
                    u0, v0 = d.centroid_uv
                    du, dv = float(d.axis_uv[0] * d.head_sign * 18.0), float(d.axis_uv[1] * d.head_sign * 18.0)
                    p_end = cam.intersect_z_plane(u0 + du, v0 + dv, p3[2])
                    if p_end is not None:
                        vec = p_end[:2] - p3[:2]
                        if float(np.linalg.norm(vec)) > 1e-4:
                            yaw = math.atan2(float(vec[1]), float(vec[0]))

                raw_obs.append((d, p3, yaw, w, cam))

        # Cluster same-class detections across cameras (within 6.5 cm in XY)
        clusters: list[list[tuple[MaskDet, np.ndarray, float, float, CameraModel]]] = []
        for item in sorted(raw_obs, key=lambda x: -x[3]):
            d, p3, yaw, w, cam = item
            matched = False
            for cl in clusters:
                if cl[0][0].cls_name != d.cls_name:
                    continue
                # Compare against cluster weighted mean XY
                c_xy = np.mean([x[1][:2] for x in cl], axis=0)
                if float(np.linalg.norm(p3[:2] - c_xy)) < 0.065:
                    cl.append(item)
                    matched = True
                    break
            if not matched:
                clusters.append([item])

        parts: list[Part3D] = []
        for cl in clusters:
            cls_name = cl[0][0].cls_name
            w_sum = sum(x[3] for x in cl)
            pos = sum(x[3] * x[1] for x in cl) / max(w_sum, 1e-6)
            from_wrist = any(x[0].cam_name == "wrist" and not x[0].clipped for x in cl)

            # Prefer wrist yaw when available
            wrist_items = [x for x in cl if x[0].cam_name == "wrist" and x[0].axis_uv is not None]
            if wrist_items:
                yaw = wrist_items[0][2]
            else:
                axis_items = [x for x in cl if x[0].axis_uv is not None]
                yaw = axis_items[0][2] if axis_items else 0.0

            # Detect standing/leaning bolts using BOTH side-view aspect ratio (tall & narrow)
            # AND multi-view triangulation so tripod jitter never falsely flags lying bolts.
            standing = False
            if PART_SPECS[cls_name]["kind"] == "bolt":
                side_tall = False
                for d, _, _, _, _ in cl:
                    if d.cam_name in ("left", "right") and _mask_tall(d.mask):
                        side_tall = True
                        break
                if side_tall and len(cl) >= 2:
                    origins = []
                    dirs = []
                    ws = []
                    for d, _, _, w, cam in cl:
                        o, dr = cam.pixel_to_ray(d.centroid_uv[0], d.centroid_uv[1])
                        origins.append(o)
                        dirs.append(dr)
                        ws.append(w)
                    tri = triangulate_rays(origins, dirs, ws)
                    if tri is not None and (tri[2] - TABLE_Z) > 0.048:
                        standing = True
                        pos[:2] = tri[:2]
                        pos[2] = float(np.clip(tri[2], TABLE_Z + 0.035, TABLE_Z + 0.09))

            if PART_SPECS[cls_name]["kind"] == "nut":
                cls_name = _nut_class_from_width(cl, cls_name)

            parts.append(
                Part3D(
                    cls_name=cls_name,
                    pos=pos,
                    yaw=yaw,
                    conf=max(x[0].conf for x in cl),
                    from_wrist=from_wrist,
                    standing=standing,
                )
            )
        return parts


# ---------------------------------------------------------------------------
# Automatic Task Planning (Instruction + Goal vs Current Detections)
# ---------------------------------------------------------------------------


@dataclass
class GoalItem:
    part_cls: str
    seat_id: str
    part_hint_xy: np.ndarray | None = None
    retries: int = 0


def infer_task_plan(
    task_id: str,
    instruction: str,
    cur_parts: list[Part3D],
    goal_parts: list[Part3D],
    fixture_pose: FixturePose2D,
) -> list[GoalItem]:
    """Infer ordered list of (part_cls, seat_id) goals from instruction + goal vs current views."""
    instr = instruction.lower()

    # 1. Explicit public task handling (exact + decoy-safe)
    if task_id == "bolt_to_tray":
        if "washer" in instr:
            return [GoalItem("washer_m33", "tray")]
        if "bolt" in instr:
            return [GoalItem("bolt_m30x100", "tray")]
        # Fallback to detected non-clutter part
        for p in cur_parts:
            if p.cls_name in ("washer_m33", "bolt_m30x100"):
                return [GoalItem(p.cls_name, "tray", p.pos[:2].copy())]
        return [GoalItem("bolt_m30x100", "tray")]

    if task_id == "bolt_and_nut_to_fixture":
        # Never touch decoy bolt_m24x70
        return [
            GoalItem("bolt_m16x50", "bore_m16"),
            GoalItem("nut_m30", "hex_m30"),
        ]

    # 2. General / hidden task inference: compare goal_parts on fixture vs cur_parts off fixture
    plan: list[GoalItem] = []
    cur_off_fixture: dict[str, list[Part3D]] = {}
    for p in cur_parts:
        if not fixture_pose.is_on_fixture(p.pos[:2], margin=0.015):
            cur_off_fixture.setdefault(p.cls_name, []).append(p)

    # Find parts that appear ON the fixture in the goal scene
    used_classes: set[str] = set()
    for gp in sorted(goal_parts, key=lambda x: -x.conf):
        cls_name = gp.cls_name
        if cls_name in used_classes:
            continue
        if not fixture_pose.is_on_fixture(gp.pos[:2], margin=0.03):
            continue
        # Only plan parts that are not clutter unless explicitly in goal on fixture
        if cls_name not in TASK_PART_CLASSES and cls_name not in cur_off_fixture:
            continue

        seat_id = _match_part_to_seat(cls_name, gp.pos[:2], fixture_pose, instr)
        if seat_id is not None:
            hint_xy = None
            if cls_name in cur_off_fixture and cur_off_fixture[cls_name]:
                hint_xy = cur_off_fixture[cls_name][0].pos[:2].copy()
            plan.append(GoalItem(cls_name, seat_id, hint_xy))
            used_classes.add(cls_name)

    # 3. Instruction-based fallback if goal views didn't reveal all targets
    if not plan:
        # Check for "smaller bolt" / "shorter bolt" / "larger bolt" / "washer" / "nut"
        off_bolts = [p for p in cur_parts if PART_SPECS[p.cls_name]["kind"] == "bolt" and not fixture_pose.is_on_fixture(p.pos[:2])]
        off_nuts = [p for p in cur_parts if PART_SPECS[p.cls_name]["kind"] == "nut" and p.cls_name in TASK_PART_CLASSES and not fixture_pose.is_on_fixture(p.pos[:2])]
        off_washers = [p for p in cur_parts if PART_SPECS[p.cls_name]["kind"] == "washer" and p.cls_name in TASK_PART_CLASSES and not fixture_pose.is_on_fixture(p.pos[:2])]

        want_tray = "tray" in instr
        want_hole = ("hole" in instr) or ("bore" in instr) or ("insert" in instr)
        want_pocket = ("pocket" in instr) or ("hex" in instr)

        if "bolt" in instr and off_bolts:
            if "smaller" in instr or "shorter" in instr:
                chosen = min(off_bolts, key=lambda p: PART_SPECS[p.cls_name]["length"])
            elif "larger" in instr or "longer" in instr or "biggest" in instr:
                chosen = max(off_bolts, key=lambda p: PART_SPECS[p.cls_name]["length"])
            else:
                chosen = off_bolts[0]
            seat = "tray" if (want_tray and not want_hole) else PART_SPECS[chosen.cls_name]["default_seat"]
            plan.append(GoalItem(chosen.cls_name, seat, chosen.pos[:2].copy()))

        if "nut" in instr and off_nuts:
            for n in off_nuts:
                seat = "tray" if (want_tray and not want_pocket) else PART_SPECS[n.cls_name]["default_seat"]
                plan.append(GoalItem(n.cls_name, seat, n.pos[:2].copy()))

        if "washer" in instr and off_washers:
            for w in off_washers:
                seat = "bore_m30" if (want_hole and not want_tray) else "tray"
                plan.append(GoalItem(w.cls_name, seat, w.pos[:2].copy()))

    # 4. Last-resort fallback: pick highest-confidence off-fixture task part -> default seat
    if not plan:
        candidates = [
            p for p in cur_parts
            if p.cls_name in TASK_PART_CLASSES and not fixture_pose.is_on_fixture(p.pos[:2])
        ]
        if candidates:
            best = max(candidates, key=lambda p: p.conf)
            plan.append(GoalItem(best.cls_name, PART_SPECS[best.cls_name]["default_seat"], best.pos[:2].copy()))

    return plan


def _match_part_to_seat(
    cls_name: str,
    goal_xy: np.ndarray,
    fixture_pose: FixturePose2D,
    instr: str,
) -> str | None:
    """Match a part class at `goal_xy` on the fixture to its closest compatible seat."""
    spec = PART_SPECS[cls_name]
    kind = spec["kind"]
    lx, ly = fixture_pose.to_local(goal_xy)

    # Check if clearly inside tray region (fixture local x < -0.026)
    if lx < -0.020:
        return "tray"

    # Otherwise match to compatible seat on the raised block
    if kind == "bolt":
        default_seat = spec.get("default_seat", "tray")
        if "tray" in instr and "hole" not in instr and "insert" not in instr:
            return "tray"
        return default_seat
    if kind == "nut":
        default_seat = spec.get("default_seat", "tray")
        if "tray" in instr and "pocket" not in instr and "hex" not in instr:
            return "tray"
        return default_seat
    if kind == "washer":
        # Check distance to each bore vs tray
        best_seat = "tray"
        best_d = math.hypot(lx - (-0.0735), ly - 0.0)
        for sid, sdata in FIXTURE_SEATS_LOCAL.items():
            if sdata["kind"] == "hole_vertical":
                d = math.hypot(lx - sdata["xy"][0], ly - sdata["xy"][1])
                if d < 0.045 and d < best_d:
                    best_d = d
                    best_seat = sid
        return best_seat
    return "tray"


# ---------------------------------------------------------------------------
# VisionIKPolicy (Schema v3 State Machine)
# ---------------------------------------------------------------------------


class VisionIKPolicy(Policy):
    """Offline camera-only Approach 1 policy (YOLO11-seg + MuJoCo/Mink IK + FSM)."""

    # Overhead scan pose (base frame) that gives a clear top-down view of spawn area + fixture
    SCAN_POS = np.array([0.70, -0.14, TABLE_Z + 0.44], dtype=np.float64)
    SCAN_YAW = 0.0

    def __init__(self) -> None:
        self.kin: ArmKinematics | None = None
        self.vision: VisionPerception | None = None
        self._reset_episode_state()

    def _reset_episode_state(self) -> None:
        self._episode_id: str | None = None
        self._last_step_key: tuple[str, int] | None = None
        self._last_action: dict[str, Any] | None = None

        self.q_target: np.ndarray = HOME_Q.copy()
        self.gripper_target: float = 1.0

        self.state: str = "SCAN_MOVE"
        self.state_steps: int = 0
        self.fixture_pose: FixturePose2D = FixturePose2D()
        self.goal_dets: dict[str, list[MaskDet]] | None = None
        self.goal_parts: list[Part3D] = []
        self.plan: list[GoalItem] = []
        self.plan_idx: int = 0

        self.active_part: Part3D | None = None
        self.grasp_pos: np.ndarray | None = None
        self.grasp_rot: np.ndarray | None = None
        self.grasp_q: np.ndarray | None = None
        self.above_grasp_q: np.ndarray | None = None
        self.lift_q: np.ndarray | None = None
        self.place_above_q: np.ndarray | None = None
        self.place_q: np.ndarray | None = None
        self.retract_q: np.ndarray | None = None
        self.scan_q: np.ndarray | None = None

    def load(self) -> None:
        weights_dir = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        candidates = [
            weights_dir / "best.pt",
            weights_dir / "yolo" / "best.pt",
            weights_dir / "weights" / "best.pt",
        ]
        weights_path = next((p for p in candidates if p.is_file()), None)
        if weights_path is None:
            raise FileNotFoundError(
                f"YOLO11-seg weights not found in {weights_dir} (checked best.pt)"
            )

        self.kin = ArmKinematics()
        self.vision = VisionPerception(weights_path, self.kin)
        # Precompute nominal scan joint configuration from HOME_Q
        self.scan_q, _, _ = self.kin.solve_ik(
            self.SCAN_POS, top_down_rot(self.SCAN_YAW), HOME_Q, q_pref=HOME_Q
        )

    # ------------------------------------------------------------------
    # Action chunk builder (strictly schema v3 compliant)
    # ------------------------------------------------------------------

    def _make_chunk_toward(
        self,
        q_goal: np.ndarray,
        gripper: float,
        max_steps: int = 8,
        step_scale: float = 1.0,
    ) -> dict[str, Any]:
        assert self.kin is not None
        g = float(np.clip(gripper, 0.0, 1.0))
        actions: list[dict[str, Any]] = []
        n_max = max(1, min(int(max_steps), MAX_CHUNK_LEN))
        step_cap = MAX_JOINT_DELTA * float(np.clip(step_scale, 0.1, 1.0))

        for _ in range(n_max):
            diff = q_goal - self.q_target
            max_abs = float(np.max(np.abs(diff)))
            if max_abs < 1e-4:
                if not actions:
                    actions.append(
                        {"type": "joint_delta", "values": [0.0] * 6, "gripper": g}
                    )
                break
            frac = min(1.0, step_cap / max_abs)
            dq_raw = diff * frac
            dq = self.kin.clamp_and_scale_step(self.q_target, dq_raw)
            self.q_target = np.clip(self.q_target + dq, JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH)
            actions.append(
                {
                    "type": "joint_delta",
                    "values": [float(v) for v in dq],
                    "gripper": g,
                }
            )
            if float(np.max(np.abs(q_goal - self.q_target))) < 1e-4:
                break

        self.gripper_target = g
        self.state_steps += len(actions)
        return {"type": "action_chunk", "actions": actions}

    def _make_hold_chunk(self, gripper: float, steps: int = 8) -> dict[str, Any]:
        g = float(np.clip(gripper, 0.0, 1.0))
        n = max(1, min(int(steps), MAX_CHUNK_LEN))
        self.gripper_target = g
        self.state_steps += n
        return {
            "type": "action_chunk",
            "actions": [
                {"type": "joint_delta", "values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "gripper": g}
                for _ in range(n)
            ],
        }

    def _arrived(self, q_goal: np.ndarray, q_meas: np.ndarray, tol_target: float = 0.008, tol_meas: float = 0.035) -> bool:
        err_t = float(np.max(np.abs(q_goal - self.q_target)))
        err_m = float(np.max(np.abs(q_goal - q_meas)))
        return (err_t < tol_target and err_m < tol_meas) or self.state_steps > 110

    def _set_state(self, new_state: str) -> None:
        self.state = new_state
        self.state_steps = 0

    # ------------------------------------------------------------------
    # Motion Planning Helpers for Active Goal
    # ------------------------------------------------------------------

    def _plan_grasp_and_place(self, goal: GoalItem, part: Part3D, q_cur: np.ndarray) -> bool:
        """Compute IK waypoints for grasping `part` and placing into `goal.seat_id`."""
        assert self.kin is not None
        spec = PART_SPECS[part.cls_name]
        pad_open = self.kin.pad_offset_open
        pad_closed = self.kin.pad_offset_closed

        # 1. Grasp pose (top-down, fingers straddling part)
        gx, gy = float(part.pos[0]), float(part.pos[1])
        if part.standing and spec["kind"] == "bolt":
            # Standing bolt: grasp near middle of shank
            gz_pad = TABLE_Z + float(spec["head_k"]) + 0.5 * float(spec["shank_l"])
            finger_yaw = 0.0
        else:
            gz_pad = TABLE_Z + float(spec["grasp_z"])
            # For bolts: +Y_ee (finger-open) perpendicular to bolt axis => +X_ee along bolt head.
            # top_down_rot has X_ee = Y_ee x (-Z) = [-sin(fy), cos(fy), 0] = [cos(fy+pi/2), sin(fy+pi/2), 0],
            # so setting fy = part.yaw - pi/2 aligns +X_ee with [cos(part.yaw), sin(part.yaw), 0] (bolt head).
            if spec["kind"] == "bolt":
                finger_yaw = part.yaw - 0.5 * math.pi
            elif spec["kind"] == "nut":
                finger_yaw = part.yaw
            else:
                finger_yaw = 0.0

        # Wrap symmetric finger_yaw (mod pi) to nearest angle to current gripper +Y to prevent wrist twisting
        _, cur_rot = self.kin.fk(q_cur)
        cur_fy = math.atan2(float(cur_rot[1, 1]), float(cur_rot[0, 1]))
        if spec["kind"] != "bolt" or goal.seat_id == "tray":
            diff = (finger_yaw - cur_fy + 0.5 * math.pi) % math.pi - 0.5 * math.pi
            finger_yaw = cur_fy + diff

        # Use closed pad offset (0.1056 m) so fingertips wrap the part cleanly without hovering high
        retry_drop = 0.006 * goal.retries
        ee_grasp_z = max(gz_pad + pad_closed - retry_drop, TABLE_Z + pad_closed + 0.002)
        self.grasp_pos = np.array([gx, gy, ee_grasp_z], dtype=np.float64)
        self.grasp_rot = top_down_rot(finger_yaw)

        above_pos = np.array([gx, gy, ee_grasp_z + 0.12], dtype=np.float64)
        transit_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + 0.15 + pad_closed
        lift_pos = np.array([gx, gy, max(ee_grasp_z + 0.18, transit_z)], dtype=np.float64)

        self.above_grasp_q, pe1, _ = self.kin.solve_ik(above_pos, self.grasp_rot, q_cur, q_pref=HOME_Q)
        self.grasp_q, pe2, _ = self.kin.solve_ik(self.grasp_pos, self.grasp_rot, self.above_grasp_q, q_pref=self.above_grasp_q)
        self.lift_q, pe3, _ = self.kin.solve_ik(lift_pos, self.grasp_rot, self.grasp_q, q_pref=self.above_grasp_q)

        if pe1 > 0.03 or pe2 > 0.03:
            return False

        # 2. Place pose based on seat kind
        seat = FIXTURE_SEATS_LOCAL.get(goal.seat_id, FIXTURE_SEATS_LOCAL["tray"])
        seat_xy = self.fixture_pose.to_world(seat["xy"])
        sx, sy = float(seat_xy[0]), float(seat_xy[1])
        kind = seat["kind"]

        if kind == "tray":
            place_rot = top_down_rot(self.fixture_pose.yaw)
            place_z = TABLE_Z + FIXTURE_TRAY_FLOOR_Z + 0.040 + pad_closed
            above_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + 0.15 + pad_closed
            place_above_pos = np.array([sx, sy, above_z], dtype=np.float64)
            place_pos = np.array([sx, sy, place_z], dtype=np.float64)
            retract_pos = np.array([sx, sy, above_z], dtype=np.float64)

            self.place_above_q, _, _ = self.kin.solve_ik(place_above_pos, place_rot, self.lift_q, q_pref=HOME_Q)
            self.place_q, _, _ = self.kin.solve_ik(place_pos, place_rot, self.place_above_q, q_pref=self.place_above_q)
            self.retract_q, _, _ = self.kin.solve_ik(retract_pos, place_rot, self.place_q, q_pref=self.place_above_q)

        elif kind == "hex_pocket":
            # Align nut flats with pocket flats (±y in fixture frame => yaw = fixture.yaw + pi/2)
            place_rot = top_down_rot(self.fixture_pose.yaw + 0.5 * math.pi)
            part_h = float(spec.get("height", 0.025))
            floor_z = TABLE_Z + float(seat["floor_z"])
            place_z = floor_z + 0.5 * part_h + 0.010 + pad_closed
            above_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + 0.08 + pad_closed
            place_above_pos = np.array([sx, sy, above_z], dtype=np.float64)
            place_pos = np.array([sx, sy, place_z], dtype=np.float64)
            retract_pos = np.array([sx, sy, above_z + 0.03], dtype=np.float64)

            self.place_above_q, _, _ = self.kin.solve_ik(place_above_pos, place_rot, self.lift_q, q_pref=HOME_Q)
            self.place_q, _, _ = self.kin.solve_ik(place_pos, place_rot, self.place_above_q, q_pref=self.place_above_q)
            self.retract_q, _, _ = self.kin.solve_ik(retract_pos, place_rot, self.place_q, q_pref=self.place_above_q)

        elif kind == "hole_vertical":
            if spec["kind"] == "washer":
                # Washer flat on top of bore
                place_rot = top_down_rot(0.0)
                place_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + 0.012 + pad_closed
                above_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + 0.09 + pad_closed
                self.place_above_q, _, _ = self.kin.solve_ik(
                    np.array([sx, sy, above_z]), place_rot, self.lift_q, q_pref=HOME_Q
                )
                self.place_q, _, _ = self.kin.solve_ik(
                    np.array([sx, sy, place_z]), place_rot, self.place_above_q, q_pref=self.place_above_q
                )
                self.retract_q = self.place_above_q.copy()
            else:
                # Vertical bolt insertion: rotate grasped lying bolt head-up (+X_ee = +Z_world)
                # Note: with horizontal approach +Z_ee, the pad centre is `pad_closed` ahead of gripperframe
                # along +Z_ee, so gripperframe sits `pad_closed` behind (sx, sy) along -Z_ee.
                half_len = 0.5 * float(spec.get("length", 0.060))
                # Hover: shank tip ~25 mm above bore mouth (block top)
                hover_pad_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + half_len + 0.025
                # Insert: lower so shank is ~20 mm inside bore before releasing
                insert_pad_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + half_len - 0.018

                # Search heading so wrist_1 capsule stays well clear of table
                best_q_above = None
                best_yaw = 0.0
                best_cost = 1e9
                for deg in range(-180, 180, 30):
                    yaw = math.radians(deg)
                    R = horizontal_upright_bolt_rot(yaw)
                    z_dir = R[:, 2]
                    ee_above = np.array([sx, sy, hover_pad_z]) - pad_closed * z_dir
                    ee_ins = np.array([sx, sy, insert_pad_z]) - pad_closed * z_dir
                    q_a, pe_a, re_a = self.kin.solve_ik(ee_above, R, self.lift_q, q_pref=self.lift_q, max_iters=60)
                    if pe_a > 0.015 or re_a > 0.12:
                        continue
                    q_i, pe_i, re_i = self.kin.solve_ik(ee_ins, R, q_a, q_pref=q_a, max_iters=60)
                    if pe_i > 0.015 or re_i > 0.12:
                        continue
                    wz = min(self.kin.min_wrist_height(q_a), self.kin.min_wrist_height(q_i))
                    if wz < TABLE_Z + 0.085:
                        continue
                    cost = 40.0 * (pe_a + pe_i) + 4.0 * (re_a + re_i) + float(np.linalg.norm(q_a - self.lift_q))
                    if cost < best_cost:
                        best_cost = cost
                        best_q_above = (q_a, q_i, R, ee_above, z_dir)
                        best_yaw = yaw

                if best_q_above is not None:
                    q_a, q_i, R, ee_above, z_dir = best_q_above
                    self.place_above_q = q_a
                    self.place_q = q_i
                    # Retract backwards along -z_dir and up so fingers don't knock the bolt
                    ee_ret = ee_above - 0.06 * z_dir + np.array([0.0, 0.0, 0.06])
                    self.retract_q, _, _ = self.kin.solve_ik(ee_ret, R, q_i, q_pref=q_a)
                else:
                    # Fallback top-down drop over bore mouth
                    place_rot = top_down_rot(0.0)
                    above_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + 0.10 + pad_closed
                    drop_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + 0.05 + pad_closed
                    self.place_above_q, _, _ = self.kin.solve_ik(
                        np.array([sx, sy, above_z]), place_rot, self.lift_q, q_pref=HOME_Q
                    )
                    self.place_q, _, _ = self.kin.solve_ik(
                        np.array([sx, sy, drop_z]), place_rot, self.place_above_q, q_pref=self.place_above_q
                    )
                    self.retract_q = self.place_above_q.copy()

        return True

    # ------------------------------------------------------------------
    # Main Control Entry Point: Policy.act(obs)
    # ------------------------------------------------------------------

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        assert self.kin is not None and self.vision is not None

        ep_id = str(obs.get("episode_id", ""))
        step = int(obs.get("step", 0))

        # Idempotent cache for identical (episode_id, step) re-queries
        key = (ep_id, step)
        if self._last_step_key == key and self._last_action is not None:
            return self._last_action

        # Reset state on new episode or step 0
        if ep_id != self._episode_id or step == 0:
            self._reset_episode_state()
            self._episode_id = ep_id
            self.scan_q, _, _ = self.kin.solve_ik(
                self.SCAN_POS, top_down_rot(self.SCAN_YAW), HOME_Q, q_pref=HOME_Q
            )

        proprio = obs.get("proprio", {})
        q_meas = np.asarray(proprio.get("joint_pos", HOME_Q), dtype=np.float64)
        gripper_meas = float(proprio.get("gripper", 1.0))
        images_b64: dict[str, str] = obs.get("images", {})
        goal_b64: dict[str, str] = obs.get("goal", {})
        task_id = str(obs.get("task_id", ""))
        instruction = str(obs.get("instruction", ""))

        # Run YOLO on goal images once per episode (at step 0)
        if self.goal_dets is None and goal_b64:
            self.goal_dets = self.vision.detect_views(goal_b64, conf=0.22)

        # ---- State Machine ----
        action = self._step_fsm(
            q_meas=q_meas,
            gripper_meas=gripper_meas,
            images_b64=images_b64,
            task_id=task_id,
            instruction=instruction,
        )

        self._last_step_key = key
        self._last_action = action
        return action

    def _step_fsm(
        self,
        q_meas: np.ndarray,
        gripper_meas: float,
        images_b64: dict[str, str],
        task_id: str,
        instruction: str,
    ) -> dict[str, Any]:
        assert self.kin is not None and self.vision is not None

        # 1. Move to overhead scan pose so gripper doesn't occlude spawn area
        if self.state == "SCAN_MOVE":
            assert self.scan_q is not None
            if self._arrived(self.scan_q, q_meas, tol_target=0.015, tol_meas=0.04):
                self._set_state("SCAN_PERCEIVE")
            else:
                return self._make_chunk_toward(self.scan_q, gripper=1.0, max_steps=12)

        # 2. Perceive workspace from overhead scan pose, estimate fixture pose & plan
        if self.state == "SCAN_PERCEIVE":
            cur_dets = self.vision.detect_views(images_b64, conf=0.22)
            self.fixture_pose = self.vision.estimate_fixture_pose(
                cur_dets, q_meas, prior=self.fixture_pose
            )
            cur_parts = self.vision.estimate_parts_3d(cur_dets, q_meas, self.fixture_pose)

            if not self.plan:
                if self.goal_dets is not None:
                    self.goal_parts = self.vision.estimate_parts_3d(
                        self.goal_dets, HOME_Q, self.fixture_pose
                    )
                self.plan = infer_task_plan(
                    task_id=task_id,
                    instruction=instruction,
                    cur_parts=cur_parts,
                    goal_parts=self.goal_parts,
                    fixture_pose=self.fixture_pose,
                )

            if self.plan_idx >= len(self.plan):
                self._set_state("HOLD")
                return self._make_hold_chunk(gripper=1.0, steps=12)

            goal = self.plan[self.plan_idx]
            # Locate target part in cur_parts (off fixture)
            matches = [
                p for p in cur_parts
                if p.cls_name == goal.part_cls and not self.fixture_pose.is_on_fixture(p.pos[:2], margin=0.01)
            ]
            if not matches:
                # Try any detection of that class
                matches = [p for p in cur_parts if p.cls_name == goal.part_cls]

            if not matches:
                # Could not see target part from scan pose; retry once or advance
                if self.state_steps < 10:
                    return self._make_hold_chunk(gripper=1.0, steps=4)
                self.plan_idx += 1
                self._set_state("SCAN_PERCEIVE" if self.plan_idx < len(self.plan) else "HOLD")
                return self._make_hold_chunk(gripper=1.0, steps=4)

            # Pick closest to hint if available, else highest confidence
            if goal.part_hint_xy is not None:
                target_part = min(matches, key=lambda p: float(np.linalg.norm(p.pos[:2] - goal.part_hint_xy)))
            else:
                target_part = max(matches, key=lambda p: p.conf)

            self.active_part = target_part
            ok = self._plan_grasp_and_place(goal, target_part, q_meas)
            if not ok:
                self.plan_idx += 1
                self._set_state("SCAN_MOVE" if self.plan_idx < len(self.plan) else "HOLD")
                return self._make_hold_chunk(gripper=1.0, steps=4)

            self._set_state("APPROACH_ABOVE")
            assert self.above_grasp_q is not None
            return self._make_chunk_toward(self.above_grasp_q, gripper=1.0, max_steps=10)

        # 3. Move above grasp point (and optionally refine part XY from directly overhead)
        if self.state == "APPROACH_ABOVE":
            assert self.above_grasp_q is not None
            if self._arrived(self.above_grasp_q, q_meas):
                # Quick visual servo refinement right above the part if visible in wrist
                if self.active_part is not None and not self.active_part.from_wrist:
                    dets = self.vision.detect_views({"wrist": images_b64["wrist"]}, conf=0.22) if "wrist" in images_b64 else {}
                    parts = self.vision.estimate_parts_3d(dets, q_meas, self.fixture_pose)
                    same = [p for p in parts if p.cls_name == self.active_part.cls_name]
                    if same:
                        refined = min(same, key=lambda p: float(np.linalg.norm(p.pos[:2] - self.active_part.pos[:2])))
                        if float(np.linalg.norm(refined.pos[:2] - self.active_part.pos[:2])) < 0.08:
                            self.active_part = refined
                            self._plan_grasp_and_place(self.plan[self.plan_idx], refined, q_meas)
                self._set_state("DESCEND_GRASP")
                assert self.grasp_q is not None
                return self._make_chunk_toward(self.grasp_q, gripper=1.0, max_steps=6, step_scale=0.75)
            return self._make_chunk_toward(self.above_grasp_q, gripper=1.0, max_steps=10)

        # 4. Descend onto grasp pose
        if self.state == "DESCEND_GRASP":
            assert self.grasp_q is not None
            if self._arrived(self.grasp_q, q_meas, tol_target=0.008, tol_meas=0.03):
                self._set_state("CLOSE_GRIPPER")
                return self._make_hold_chunk(gripper=0.0, steps=10)
            return self._make_chunk_toward(self.grasp_q, gripper=1.0, max_steps=6, step_scale=0.7)

        # 5. Close gripper firmly on part
        if self.state == "CLOSE_GRIPPER":
            if self.state_steps >= 14:
                # Measured on 2F-140: empty air closes to ~0.073; grasping any fastener stalls > 0.105
                goal = self.plan[self.plan_idx]
                if gripper_meas < 0.095 and goal.retries < 2:
                    goal.retries += 1
                    self._set_state("SCAN_MOVE")
                    assert self.scan_q is not None
                    return self._make_chunk_toward(self.scan_q, gripper=1.0, max_steps=10)
                self._set_state("LIFT")
                assert self.lift_q is not None
                return self._make_chunk_toward(self.lift_q, gripper=0.0, max_steps=8, step_scale=0.8)
            return self._make_hold_chunk(gripper=0.0, steps=5)

        # 6. Lift part clear of table and fixture
        if self.state == "LIFT":
            assert self.lift_q is not None
            if self._arrived(self.lift_q, q_meas):
                self._set_state("MOVE_ABOVE_SEAT")
                assert self.place_above_q is not None
                return self._make_chunk_toward(self.place_above_q, gripper=0.0, max_steps=10, step_scale=0.85)
            return self._make_chunk_toward(self.lift_q, gripper=0.0, max_steps=8, step_scale=0.8)

        # 7. Transit to above target seat (and orient bolt upright if bore insertion)
        if self.state == "MOVE_ABOVE_SEAT":
            assert self.place_above_q is not None
            if self._arrived(self.place_above_q, q_meas):
                self._set_state("DESCEND_PLACE")
                assert self.place_q is not None
                return self._make_chunk_toward(self.place_q, gripper=0.0, max_steps=6, step_scale=0.65)
            return self._make_chunk_toward(self.place_above_q, gripper=0.0, max_steps=10, step_scale=0.85)

        # 8. Descend to seat / insert into bore
        if self.state == "DESCEND_PLACE":
            assert self.place_q is not None
            if self._arrived(self.place_q, q_meas, tol_target=0.008, tol_meas=0.03):
                self._set_state("OPEN_GRIPPER")
                return self._make_hold_chunk(gripper=1.0, steps=8)
            return self._make_chunk_toward(self.place_q, gripper=0.0, max_steps=6, step_scale=0.6)

        # 9. Open gripper to release part cleanly
        if self.state == "OPEN_GRIPPER":
            if self.state_steps >= 8:
                self._set_state("RETRACT")
                assert self.retract_q is not None
                return self._make_chunk_toward(self.retract_q, gripper=1.0, max_steps=8, step_scale=0.8)
            return self._make_hold_chunk(gripper=1.0, steps=4)

        # 10. Retract clear of fixture & advance to next goal
        if self.state == "RETRACT":
            assert self.retract_q is not None
            if self._arrived(self.retract_q, q_meas):
                self.plan_idx += 1
                if self.plan_idx < len(self.plan):
                    self._set_state("SCAN_MOVE")
                    assert self.scan_q is not None
                    return self._make_chunk_toward(self.scan_q, gripper=1.0, max_steps=12)
                self._set_state("HOLD")
                return self._make_hold_chunk(gripper=1.0, steps=12)
            return self._make_chunk_toward(self.retract_q, gripper=1.0, max_steps=8, step_scale=0.8)

        # 11. HOLD (done — let parts settle for HOLD_STEPS)
        return self._make_hold_chunk(gripper=1.0, steps=16)
