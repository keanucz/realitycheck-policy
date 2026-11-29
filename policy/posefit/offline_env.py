"""Zero-shortcut OfflineEnvAdapter for PoseFitPolicy (ZERO rc_engine runtime dependency).

Provides:
1. Standalone UR12e + Robotiq 2F-140 + Gemini 335Lg wrist-camera MuJoCo FK/Jacobian/collision
   model compiled from pure inline MJCF XML (bit-for-bit kinematically identical to TabletopEnv).
2. Pure-Python FixturePose, Seat, seats_for, PartSpec, KIT_SPECS, and exact analytical convex
   hull pieces for all 13 Reality Check kit fasteners.
3. Multi-view wrist-RGB fixture pose estimator (HSV cyan + YOLO fallback) and pure-RGB part
   discovery + 3D silhouette pose fitting (NO pclasses cheat, NO ground-truth reads).
4. Rigid held-part tracking from live FK (with parallel-jaw lateral centering) + 1-frame wrist
   RGB re-fit after lay-down maneuvers.
5. Exact duck-typed `env` interface expected by `SafeArm`, `GeneralController`, and `task_router`.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import cv2
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

# ---------------------------------------------------------------------------
# Constants (matching real cell & embodiment)
# ---------------------------------------------------------------------------

W, H = 640, 360
NUM_JOINTS = 6
CONTROL_DT = 0.05
MAX_JOINT_DELTA = 0.05
BASE_Z = 0.187
WRIST_FOVY = 61.1

HOME_Q = np.array(
    [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307],
    dtype=float,
)

# Defensive safety limits for wrist survey
SURVEY_MAX_FLANGE_Y = 0.45
SURVEY_MAX_FLANGE_SPEED = 0.30
SURVEY_SAFE_J3_RANGE = (-2.60, -0.50)

SURVEY_WAYPOINTS: tuple[tuple[str, np.ndarray], ...] = (
    ("home", HOME_Q.copy()),
    ("fwd_right", HOME_Q + np.array([0.0, 0.0, 0.0, 0.55, -0.25, 0.0])),
    ("fwd_left", HOME_Q + np.array([0.0, 0.0, 0.0, 0.55, 0.15, 0.0])),
)

SURVEY_WAYPOINTS_2V: tuple[tuple[str, np.ndarray], ...] = (
    ("home", HOME_Q.copy()),
    ("fwd_center", HOME_Q + np.array([0.0, 0.0, 0.0, 0.45, -0.05, 0.0])),
)

# Rigidly mounted open-gripper finger silhouettes in the 640x360 wrist frame
# (invariant to arm joint angles because both wrist camera and gripper mount on tool_mount).
_RIGHT_FINGER_POLY = np.array([[108, 359], [115, 288], [192, 210], [250, 210], [250, 325], [225, 359]], dtype=np.int32)
_LEFT_FINGER_POLY = np.array([[428, 324], [428, 210], [452, 210], [588, 294], [600, 359], [458, 359]], dtype=np.int32)

GRASP_MIN_OPENING = 0.095
OPEN_TIP_DEPTH = 0.115

# ---------------------------------------------------------------------------
# Fixture geometry & seats (pure Python, exact fixture_v3.json)
# ---------------------------------------------------------------------------

MM = 0.001
FIXTURE_ORIGIN = (0.594, 0.009, 0.0)
NOMINAL_YAW = math.radians(-90.0)

FIXTURE_SPEC: dict[str, Any] = {
    "footprint": [250.0, 230.0],
    "height": 115.0,
    "base_floor_z": 4.0,
    "tray": {
        "inner_x": [-121.0, -26.0],
        "inner_y": [-111.0, 111.0],
        "wall": 4.0,
        "wall_top_z": 22.0,
        "floor_z": 4.0,
    },
    "block": {
        "x": [-26.0, 125.0],
        "y": [-115.0, 115.0],
        "top_z": 115.0,
        "edge_chamfer": 2.0,
    },
    "bores": [
        {"id": "bore_m24", "xy": [7.2, 86.0], "diameter": 28.0, "depth": 75.0, "mouth_chamfer": 8.0, "floor_z": 40.0, "part": "M24x70"},
        {"id": "bore_m16", "xy": [7.2, 3.5], "diameter": 20.0, "depth": 55.0, "mouth_chamfer": 8.0, "floor_z": 60.0, "part": "M16x50"},
        {"id": "bore_m30", "xy": [7.2, -82.5], "diameter": 35.0, "depth": 105.0, "mouth_chamfer": 8.0, "floor_z": 10.0, "part": "M30x100"},
    ],
    "hex_pockets": [
        {"id": "hex_m30", "xy": [77.35, 77.5], "across_flats": 51.0, "depth": 13.0, "mouth_chamfer": 4.0, "floor_z": 102.0, "flats_facing": "±y", "part": "M30 nut"},
        {"id": "hex_m36", "xy": [77.35, -5.0], "across_flats": 60.0, "depth": 15.0, "mouth_chamfer": 4.0, "floor_z": 100.0, "flats_facing": "±y", "part": "M36 nut"},
        {"id": "hex_m24", "xy": [77.35, -82.5], "across_flats": 41.0, "depth": 10.0, "mouth_chamfer": 4.0, "floor_z": 105.0, "flats_facing": "±y", "part": "M24 nut"},
    ],
}
HALF_FOOTPRINT = (0.5 * FIXTURE_SPEC["footprint"][0] * MM, 0.5 * FIXTURE_SPEC["footprint"][1] * MM)
LEAN_FACE = round((-math.pi / 2 - NOMINAL_YAW) / (math.pi / 2)) % 4


@dataclass(frozen=True)
class FixturePose:
    x: float = FIXTURE_ORIGIN[0]
    y: float = FIXTURE_ORIGIN[1]
    yaw: float = NOMINAL_YAW

    def to_world(self, local: Sequence[float]) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        lx, ly = float(local[0]), float(local[1])
        return np.array([self.x + c * lx - s * ly, self.y + s * lx + c * ly], dtype=float)

    def to_local(self, world: Sequence[float]) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = float(world[0]) - self.x, float(world[1]) - self.y
        return np.array([c * dx + s * dy, -s * dx + c * dy], dtype=float)

    def quat(self) -> np.ndarray:
        return np.array([math.cos(0.5 * self.yaw), 0.0, 0.0, math.sin(0.5 * self.yaw)], dtype=float)


NOMINAL_POSE = FixturePose()


@dataclass(frozen=True)
class Seat:
    seat_id: str
    kind: str  # "tray", "hole_vertical", "hex_pocket"
    xy: tuple[float, float]
    floor_z: float
    top_z: float
    diameter: float = 0.0
    chamfer: float = 0.0
    across_flats: float = 0.0
    flat_normal_yaw: float = 0.0
    x_range: tuple[float, float] = (0.0, 0.0)
    y_range: tuple[float, float] = (0.0, 0.0)
    intended_part: str = ""
    pose: FixturePose = NOMINAL_POSE
    half: tuple[float, float] = (0.0, 0.0)

    @property
    def yaw(self) -> float:
        return self.pose.yaw

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    @property
    def apothem(self) -> float:
        return 0.5 * self.across_flats


def seats_for(spec: dict[str, Any] = FIXTURE_SPEC, pose: FixturePose = NOMINAL_POSE) -> dict[str, Seat]:
    oz = FIXTURE_ORIGIN[2]
    top = oz + spec["block"]["top_z"] * MM

    def world_xy(local_mm: Sequence[float]) -> tuple[float, float]:
        x, y = pose.to_world((local_mm[0] * MM, local_mm[1] * MM))
        return (float(x), float(y))

    tray = spec["tray"]
    centre = world_xy([0.5 * sum(tray["inner_x"]), 0.5 * sum(tray["inner_y"])])
    half = (0.5 * (tray["inner_x"][1] - tray["inner_x"][0]) * MM, 0.5 * (tray["inner_y"][1] - tray["inner_y"][0]) * MM)
    seats: dict[str, Seat] = {
        "tray": Seat(
            "tray", "tray", xy=centre,
            floor_z=oz + tray["floor_z"] * MM, top_z=oz + tray["wall_top_z"] * MM,
            x_range=(centre[0] - half[0], centre[0] + half[0]),
            y_range=(centre[1] - half[1], centre[1] + half[1]),
            pose=pose, half=half,
        ),
    }
    for bore in spec["bores"]:
        seats[bore["id"]] = Seat(
            bore["id"], "hole_vertical", world_xy(bore["xy"]),
            oz + bore["floor_z"] * MM, top,
            diameter=bore["diameter"] * MM, chamfer=bore["mouth_chamfer"] * MM,
            intended_part=bore["part"], pose=pose,
        )
    for pocket in spec["hex_pockets"]:
        seats[pocket["id"]] = Seat(
            pocket["id"], "hex_pocket", world_xy(pocket["xy"]),
            oz + pocket["floor_z"] * MM, top,
            across_flats=pocket["across_flats"] * MM, chamfer=pocket["mouth_chamfer"] * MM,
            flat_normal_yaw=math.pi / 2 + pose.yaw, intended_part=pocket["part"], pose=pose,
        )
    return seats


def lean_face(spec: dict[str, Any], pose: FixturePose, u: float = 0.0) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    out = np.array([(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][LEAN_FACE])
    (x0, x1), (y0, y1) = ((v * MM for v in spec["block"][k]) for k in ("x", "y"))
    depth = (x1, y1, -x0, -y0)[LEAN_FACE]
    span = (y0, y1) if LEAN_FACE % 2 == 0 else (x0, x1)
    local = depth * out + u * np.abs(out[::-1])
    inward = -pose.to_world(out) + pose.to_world((0.0, 0.0))
    return pose.to_world(local), inward, span


def _fixture_box_pieces(spec: dict[str, Any] = FIXTURE_SPEC) -> list[np.ndarray]:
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


# ---------------------------------------------------------------------------
# Fastener kit specs & exact analytical convex hulls (zero OBJ files needed)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PartSpec:
    part_id: str
    shape: str  # "bolt", "nut", "washer"
    across_flats: float = 0.0
    thickness: float = 0.0
    hole: float = 0.0
    outer_diameter: float = 0.0
    diameter: float = 0.0
    length: float = 0.0
    head_height: float = 0.0
    com_x: float = 0.0

    @property
    def head_local_x(self) -> float:
        return 0.5 * self.length

    @property
    def under_head_x(self) -> float:
        return 0.5 * (self.length - self.head_height)

    @property
    def tip_x(self) -> float:
        return -0.5 * (self.length + self.head_height)

    @property
    def lying_radius(self) -> float:
        return 0.5 * self.across_flats if self.shape == "bolt" else 0.5 * self.thickness

    @property
    def footprint(self) -> float:
        if self.shape == "bolt":
            return 0.5 * (self.length + self.head_height)
        if self.shape == "nut":
            return self.across_flats / math.sqrt(3.0)
        return 0.5 * self.outer_diameter


KIT_SPECS: dict[str, PartSpec] = {
    "bolt_m16x50": PartSpec("bolt_m16x50", "bolt", across_flats=0.024, diameter=0.016, length=0.050, head_height=0.010, com_x=0.006103),
    "bolt_m24x70": PartSpec("bolt_m24x70", "bolt", across_flats=0.036, diameter=0.024, length=0.070, head_height=0.015, com_x=0.008942),
    "bolt_m30x100": PartSpec("bolt_m30x100", "bolt", across_flats=0.046, diameter=0.030, length=0.100, head_height=0.0187, com_x=0.012175),
    "nut_m24": PartSpec("nut_m24", "nut", across_flats=0.036, thickness=0.0215, hole=0.024),
    "nut_m30": PartSpec("nut_m30", "nut", across_flats=0.046, thickness=0.0256, hole=0.030),
    "nut_m36": PartSpec("nut_m36", "nut", across_flats=0.055, thickness=0.0310, hole=0.036),
    "washer_m33": PartSpec("washer_m33", "washer", thickness=0.005, hole=0.034, outer_diameter=0.060),
    # Clutter parts
    "nut_m12": PartSpec("nut_m12", "nut", across_flats=0.018, thickness=0.0108, hole=0.012),
    "nut_m16": PartSpec("nut_m16", "nut", across_flats=0.024, thickness=0.0148, hole=0.016),
    "nut_m20": PartSpec("nut_m20", "nut", across_flats=0.030, thickness=0.0180, hole=0.020),
    "washer_m12": PartSpec("washer_m12", "washer", thickness=0.0025, hole=0.013, outer_diameter=0.024),
    "washer_m16": PartSpec("washer_m16", "washer", thickness=0.0030, hole=0.017, outer_diameter=0.030),
    "washer_m20": PartSpec("washer_m20", "washer", thickness=0.0030, hole=0.021, outer_diameter=0.037),
}

PRIMARY_KIT_CLASSES: dict[str, tuple[str, ...]] = {
    "bolt": ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100"),
    "nut": ("nut_m24", "nut_m30", "nut_m36"),
    "washer": ("washer_m33",),
}


def part_convex_pieces(part_id: str) -> list[np.ndarray]:
    """Exact analytical convex hull pieces for `part_id` in its body frame (matches OBJ meshes)."""
    p = KIT_SPECS[part_id]
    if p.shape == "bolt":
        # Hex head along +x: flats facing +-z, corners along +-y
        r_hex = p.across_flats / math.sqrt(3.0)
        x0, x1 = p.under_head_x, p.under_head_x + p.head_height
        head = []
        for x in (x0, x1):
            for k in range(6):
                a = k * math.pi / 3.0
                head.append([x, r_hex * math.cos(a), r_hex * math.sin(a)])
        # Cylindrical shank along +x from tip_x to under_head_x
        r_sh = 0.5 * p.diameter
        shank = []
        for x in (p.tip_x, p.under_head_x):
            for k in range(16):
                a = 2.0 * math.pi * k / 16.0
                shank.append([x, r_sh * math.cos(a), r_sh * math.sin(a)])
        return [np.array(head, dtype=float), np.array(shank, dtype=float)]
    if p.shape == "nut":
        # Hex prism along +z: flats facing +-x, corners along +-y (matching nut_m*.obj)
        r_hex = p.across_flats / math.sqrt(3.0)
        hz = 0.5 * p.thickness
        verts = []
        for z in (-hz, hz):
            for k in range(6):
                a = k * math.pi / 3.0 + math.pi / 6.0
                verts.append([r_hex * math.cos(a), r_hex * math.sin(a), z])
        return [np.array(verts, dtype=float)]
    # Washer: cylinder along +z
    r_out = 0.5 * p.outer_diameter
    hz = 0.5 * p.thickness
    verts = []
    for z in (-hz, hz):
        for k in range(16):
            a = 2.0 * math.pi * k / 16.0
            verts.append([r_out * math.cos(a), r_out * math.sin(a), z])
    return [np.array(verts, dtype=float)]


_PART_PIECES_CACHE: dict[str, list[np.ndarray]] = {
    pid: part_convex_pieces(pid) for pid in KIT_SPECS
}


# ---------------------------------------------------------------------------
# Rotation & projection helpers (pure NumPy/OpenCV/SciPy)
# ---------------------------------------------------------------------------

def Rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def Rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def Ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def project(P: np.ndarray, cam: tuple[np.ndarray, np.ndarray, float]) -> np.ndarray:
    R, t, f = cam
    pc = (P - t) @ R
    z = np.minimum(pc[:, 2], -1e-3)
    return np.c_[W / 2 - 0.5 + f * pc[:, 0] / -z, H / 2 - 0.5 - f * pc[:, 1] / -z]


def ray_table(uv: Sequence[float], cam: tuple[np.ndarray, np.ndarray, float], z: float) -> np.ndarray:
    R, t, f = cam
    dw = R @ np.array([(uv[0] + 0.5 - W / 2) / f, -(uv[1] + 0.5 - H / 2) / f, -1.0])
    return (t + (z - t[2]) / dw[2] * dw)[:2]


def iou(a: np.ndarray, b: np.ndarray, care: np.ndarray | None = None) -> float:
    if care is not None:
        a, b = a & care, b & care
    u = int((a | b).sum())
    return float((a & b).sum()) / u if u else 0.0


def filled(mask: np.ndarray) -> np.ndarray:
    out = np.zeros((H, W), np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, 1, -1)
    return out.astype(bool)


def hulls_roi(pts: Sequence[np.ndarray], cam: tuple[np.ndarray, np.ndarray, float], bbox: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    mask = np.zeros((2 * bh, 2 * bw), np.uint8)
    for P in pts:
        uv = (np.clip(project(P, cam), -2000, 4000) - [x0, y0]) * 2 + 0.5
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(uv * 16).astype(np.int32)), 1, shift=4)
    return mask.reshape(bh, 2, bw, 2).min(axis=(1, 3)).astype(bool)


def hulls_roi_1x(pts: Sequence[np.ndarray], cam: tuple[np.ndarray, np.ndarray, float], bbox: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for P in pts:
        uv = np.clip(project(P, cam), -2000, 4000) - [x0, y0]
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(uv * 16).astype(np.int32)), 1, shift=4)
    return mask.astype(bool)


def fit_part(
    obs: Sequence[np.ndarray],
    cares: Sequence[np.ndarray],
    cams: Sequence[tuple[np.ndarray, np.ndarray, float]],
    pieces: Sequence[np.ndarray],
    z: float,
    R0: np.ndarray,
    yaw_angles: int = 12,
    yaw_period: float = 2.0 * math.pi,
) -> tuple[float, float, float, float, int]:
    """Fit resting (x, y, yaw) of a part from 1..3 camera masks. Returns (x, y, yaw, cost, evals)."""
    rois = []
    for o, k, c in zip(obs, cares, cams):
        ys, xs = np.nonzero(o)
        if ys.size == 0:
            continue
        pad = 36
        x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)
        y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
        rois.append((o[y0:y1, x0:x1], k[y0:y1, x0:x1], c, (x0, y0, x1, y1)))
    if not rois:
        return 0.65, -0.15, 0.0, 1.0, 0

    def cost_1x(p: np.ndarray) -> float:
        R, t = (Rz(float(p[2])) @ R0).T, [float(p[0]), float(p[1]), z]
        pts = [P @ R + t for P in pieces]
        return sum(1.0 - iou(hulls_roi_1x(pts, c, bb), o, k) for o, k, c, bb in rois) / len(rois)

    def cost_2x(p: np.ndarray) -> float:
        R, t = (Rz(float(p[2])) @ R0).T, [float(p[0]), float(p[1]), z]
        pts = [P @ R + t for P in pieces]
        return sum(1.0 - iou(hulls_roi(pts, c, bb), o, k) for o, k, c, bb in rois) / len(rois)

    big = int(np.argmax([o.sum() for o in obs]))
    ys, xs = np.nonzero(obs[big])
    c0 = ray_table([float(xs.mean()), float(ys.mean())], cams[big], z)
    off0 = (np.vstack(pieces) @ R0.T).mean(0)

    def start(a: float) -> list[float]:
        o = Rz(a) @ off0
        return [float(c0[0] - o[0]), float(c0[1] - o[1]), float(a)]

    # Fast 1x coarse yaw sweep, then 2x subpixel polish on top-2 candidates
    angles = [0.0] if yaw_angles <= 1 else list(np.arange(yaw_angles) * (yaw_period / yaw_angles))
    best: list[tuple[float, list[float]]] = []
    n = 0
    for a in angles:
        r = minimize(
            lambda q: cost_1x([q[0], q[1], a]),
            start(float(a))[:2],
            method="Powell",
            options={"xtol": 2e-3, "ftol": 2e-3, "maxfev": 25},
        )
        best = sorted(best + [(float(r.fun), [float(r.x[0]), float(r.x[1]), float(a)])], key=lambda t: t[0])[:2]
        n += int(r.nfev)
    out = None
    for _, x0 in best:
        if yaw_angles <= 1:
            r = minimize(lambda q: cost_2x([q[0], q[1], 0.0]), x0[:2], method="Powell", options={"xtol": 1e-4, "ftol": 1e-5, "maxfev": 80})
            n += int(r.nfev)
            cand = (float(r.fun), float(r.x[0]), float(r.x[1]), 0.0)
        else:
            r = minimize(cost_2x, x0, method="Powell", options={"xtol": 1e-4, "ftol": 1e-5, "maxfev": 140})
            n += int(r.nfev)
            cand = (float(r.fun), float(r.x[0]), float(r.x[1]), float(r.x[2]))
        if out is None or cand[0] < out[0]:
            out = cand
    return out[1], out[2], out[3], out[0], n


def _bolt_lying_pose(verts: np.ndarray) -> tuple[float, np.ndarray]:
    xz = verts[:, [0, 2]]
    hull = ConvexHull(xz)
    best = None
    for eq in hull.equations:
        nx, nz = float(eq[0]), float(eq[1])
        if nz >= -0.5:
            continue
        pitch = math.atan2(nx, -nz)
        R = Ry(pitch)
        zs = (verts @ R.T)[:, 2]
        z_rest = float(-zs.min())
        bot = verts[zs - zs.min() < 1e-3, 0]
        if bot.size >= 2 and bot.min() < 0.0 < bot.max():
            span = float(bot.max() - bot.min())
            if best is None or span > best[0]:
                best = (span, z_rest, R)
    if best is not None:
        return best[1], best[2]
    return float(-verts[:, 2].min()), np.eye(3)


def tip_over_angle(part: PartSpec) -> float:
    return math.atan2(0.5 * part.across_flats, 0.5 * (part.length + part.head_height) - part.com_x)


def lean_pose(part: PartSpec, fixture: FixturePose, spec: dict[str, Any], u: float, theta: float) -> tuple[np.ndarray, np.ndarray]:
    point, inward, _span = lean_face(spec, fixture, u)
    n = np.append(inward, 0.0)
    up = np.array([0.0, 0.0, 1.0])
    c, s = math.cos(theta), math.sin(theta)
    x = -c * up - s * n
    z = (n + s * x) / c
    full = part.length + part.head_height
    face = np.append(point, 0.0)
    out = s * full - c * 0.5 * (part.across_flats - part.diameter) + 0.0005
    edge = face - out * n + 0.0005 * up
    R = np.column_stack([x, np.cross(z, x), z])
    pos = edge - 0.5 * full * x - 0.5 * part.across_flats * z
    return pos, R


def canonical_resting_templates(
    part: PartSpec,
    pieces: Sequence[np.ndarray],
    fixture_pose: FixturePose,
    states: Sequence[str] | None = None,
) -> list[tuple[str, float, np.ndarray]]:
    """Canonical (state_name, z, R0) templates computed purely from part & fitted-fixture geometry."""
    verts = np.vstack(pieces)
    if part.shape == "bolt":
        all_t: dict[str, tuple[float, np.ndarray]] = {}
        z_lying, R_lying = _bolt_lying_pose(verts)
        all_t["lying"] = (z_lying, R_lying)
        R_stand = Ry(math.pi / 2.0)
        z_stand = float(-(verts @ R_stand.T)[:, 2].min())
        all_t["standing"] = (z_stand, R_stand)
        theta = tip_over_angle(part) + math.radians(5.5)
        lp_pos, R_lean = lean_pose(part, fixture_pose, FIXTURE_SPEC, 0.0, theta)
        all_t["leaning"] = (float(lp_pos[2]), R_lean)
        wanted = states or ("lying", "standing", "leaning")
        return [(st, *all_t[st]) for st in wanted if st in all_t]

    if part.shape == "nut":
        z_flat = float(-(verts[:, 2]).min())
        R_edge = Rx(math.pi / 2.0) @ Rz(-math.pi / 6.0)
        z_edge = float(-(verts @ R_edge.T)[:, 2].min())
        all_t = {"flat": (z_flat, np.eye(3)), "on_edge": (z_edge, R_edge), "edge": (z_edge, R_edge)}
        wanted = states or ("flat", "on_edge")
        out = []
        for st in wanted:
            key = "on_edge" if st == "edge" else st
            if key in all_t:
                out.append((key, *all_t[key]))
        return out

    return [("flat", float(-(verts[:, 2]).min()), np.eye(3))]


# ---------------------------------------------------------------------------
# Standalone UR12e + tool_mount + wrist cam + table + fixture MJCF
# ---------------------------------------------------------------------------

def _build_standalone_mjcf() -> str:
    tool_yaw = 7.0 * math.pi / 8.0
    tm_qw = math.cos(tool_yaw / 2.0)
    tm_qz = math.sin(tool_yaw / 2.0)

    # Fixture outer 5 boxes in fixture-local metres
    fx, fy = FIXTURE_SPEC["footprint"]
    X0, X1, Y0, Y1 = -fx / 2, fx / 2, -fy / 2, fy / 2
    floor = FIXTURE_SPEC["base_floor_z"]
    tray = FIXTURE_SPEC["tray"]
    wall, wall_top = tray["wall"], tray["wall_top_z"]
    bx0, bx1 = FIXTURE_SPEC["block"]["x"]
    by0, by1 = FIXTURE_SPEC["block"]["y"]
    top = FIXTURE_SPEC["block"]["top_z"]
    fix_boxes = [
        ((X0, Y0, 0.0), (X1, Y1, floor)),
        ((X0, Y0, floor), (X0 + wall, Y1, wall_top)),
        ((X0 + wall, Y0, floor), (bx0, Y0 + wall, wall_top)),
        ((X0 + wall, Y1 - wall, floor), (bx0, Y1, wall_top)),
        ((bx0, by0, floor), (bx1, by1, top)),
    ]
    fix_geoms = []
    for i, (lo, hi) in enumerate(fix_boxes):
        cx = 0.5 * (lo[0] + hi[0]) * MM
        cy = 0.5 * (lo[1] + hi[1]) * MM
        cz = 0.5 * (lo[2] + hi[2]) * MM
        sx = 0.5 * (hi[0] - lo[0]) * MM
        sy = 0.5 * (hi[1] - lo[1]) * MM
        sz = 0.5 * (hi[2] - lo[2]) * MM
        fix_geoms.append(
            f'<geom name="fixture_box_{i}" type="box" pos="{cx:.6f} {cy:.6f} {cz:.6f}" '
            f'size="{sx:.6f} {sy:.6f} {sz:.6f}" contype="1" conaffinity="1" group="3"/>'
        )
    fix_geoms_str = "\n      ".join(fix_geoms)
    fq = NOMINAL_POSE.quat()

    return f"""<mujoco model="ur12e_offline_fk">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="implicitfast"/>
  <worldbody>
    <geom name="table" type="box" pos="0.621 0.0361 -0.07985" quat="0.7071067811865476 0 0 0.7071067811865476"
          size="1.27365 0.53195 0.07985" contype="1" conaffinity="1"/>

    <body name="fixture" mocap="true" pos="{FIXTURE_ORIGIN[0]} {FIXTURE_ORIGIN[1]} 0"
          quat="{fq[0]:.8f} {fq[1]:.8f} {fq[2]:.8f} {fq[3]:.8f}">
      {fix_geoms_str}
    </body>

    <body name="base_link" pos="0 0 {BASE_Z}">
      <body name="base_link_inertia" quat="0 0 0 1">
        <inertial pos="0 0 0" mass="4" diaginertia="0.01125 0.00610633 0.00610633"/>
        <body name="shoulder_link" pos="0 0 0.1807">
          <inertial pos="0.021 -0.027 0" mass="7.369" diaginertia="0.0353866 0.0352903 0.0202532"/>
          <joint name="shoulder_pan_joint" pos="0 0 0" axis="0 0 1" range="-6.28319 6.28319"/>
          <geom name="shoulder_collision" type="capsule" pos="0 0 0" size="0.078 0.07" contype="1" conaffinity="1" group="3"/>
          <body name="upper_arm_link" quat="0.707107 0.707107 0 0">
            <inertial pos="-0.2327 0 0.158" mass="13.051" diaginertia="0.77068 0.769758 0.0278114"/>
            <joint name="shoulder_lift_joint" pos="0 0 0" axis="0 0 1" range="-6.28319 6.28319"/>
            <geom name="upper_arm_joint_collision" type="capsule" pos="0 0 0.08" size="0.075 0.07" contype="1" conaffinity="1" group="3"/>
            <geom name="upper_arm_collision" type="capsule" fromto="-0.08 0 0.1762 -0.54 0 0.1762" size="0.065" contype="1" conaffinity="1" group="3"/>
            <body name="forearm_link" pos="-0.6127 0 0">
              <inertial pos="-0.33155 0 0.068" mass="3.989" diaginertia="0.30928 0.306743 0.00985709"/>
              <joint name="elbow_joint" pos="0 0 0" axis="0 0 1" range="-2.792526803190927 2.792526803190927"/>
              <geom name="forearm_collision" type="capsule" fromto="-0.08 0 0.04 -0.48 0 0.04" size="0.048" contype="1" conaffinity="1" group="3"/>
              <body name="wrist_1_link" pos="-0.57155 0 0.17415">
                <inertial pos="0 -0.018 0.007" mass="2.1" diaginertia="0.00296017 0.00269992 0.00209991"/>
                <joint name="wrist_1_joint" pos="0 0 0" axis="0 0 1" range="-6.28319 6.28319"/>
                <geom name="wrist_1_collision" type="capsule" fromto="0 -0.02 0 0 -0.10 0" size="0.045" contype="1" conaffinity="1" group="3"/>
                <body name="wrist_2_link" pos="0 -0.11985 -2.45816e-11" quat="0.707107 0.707107 0 0">
                  <inertial pos="0 0.018 -0.007" mass="1.98" diaginertia="0.00296017 0.00269992 0.00209991"/>
                  <joint name="wrist_2_joint" pos="0 0 0" axis="0 0 1" range="-6.28319 6.28319"/>
                  <geom name="wrist_2_collision" type="capsule" fromto="0 0.02 0 0 0.08 0" size="0.042" contype="1" conaffinity="1" group="3"/>
                  <body name="wrist_3_link" pos="0 0.11655 -2.39048e-11" quat="0.707107 -0.707107 0 0">
                    <inertial pos="0 0 -0.026" mass="0.615" diaginertia="0.00041 0.0004 0.00034"/>
                    <joint name="wrist_3_joint" pos="0 0 0" axis="0 0 1" range="-6.28319 6.28319"/>
                    <geom name="wrist_3_collision" type="cylinder" pos="0 0 -0.025" size="0.045 0.025" contype="1" conaffinity="1" group="3"/>
                    <body name="flange" quat="0.5 -0.5 -0.5 -0.5">
                      <body name="tool0" quat="0.5 0.5 0.5 0.5">
                        <body name="tool_mount" quat="{tm_qw:.12f} 0 0 {tm_qz:.12f}">
                          <camera name="wrist" pos="0.0140 0.1103 0.0649" xyaxes="-1 0 0 0 0.92388 0.38268" fovy="{WRIST_FOVY}"/>
                          <geom name="spacer_collision" type="cylinder" pos="0 0 0.0122" size="0.0315 0.0122" contype="1" conaffinity="1" group="3"/>
                          <geom name="wrist_mount_puck_collision" type="cylinder" pos="0 0 0.0058" size="0.045 0.0122" contype="1" conaffinity="1" group="3"/>
                          <geom name="wrist_mount_tube_collision" type="cylinder" fromto="0 0.045 0.0056 0 0.113 0.0056" size="0.011" contype="1" conaffinity="1" group="3"/>
                          <geom name="wrist_mount_plate_collision" type="box" pos="0 0.12465 0.0136" size="0.045 0.01175 0.019" contype="1" conaffinity="1" group="3"/>
                          <geom name="wrist_camera_collision" type="box" pos="0.00027 0.116216 0.050702" quat="0.9807853 0.1950903 0 0" size="0.04475 0.0125 0.01535" contype="1" conaffinity="1" group="3"/>
                          <body name="gripper/base_mount" pos="0 0 0.0314">
                            <site name="gripperframe" pos="0 0 0.100" quat="0.7071 0 0 -0.7071" size="0.005"/>
                          </body>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <body name="gripper_state" pos="0 0 -5">
      <joint name="gripper_opening_joint" type="slide" axis="0 0 1" range="0 1"/>
      <inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>
    </body>
  </worldbody>

  <contact>
    <exclude body1="shoulder_link" body2="upper_arm_link"/>
    <exclude body1="upper_arm_link" body2="forearm_link"/>
    <exclude body1="forearm_link" body2="wrist_1_link"/>
    <exclude body1="wrist_1_link" body2="wrist_2_link"/>
    <exclude body1="wrist_2_link" body2="wrist_3_link"/>
    <exclude body1="wrist_3_link" body2="tool_mount"/>
    <exclude body1="wrist_2_link" body2="tool_mount"/>
    <exclude body1="wrist_1_link" body2="tool_mount"/>
    <exclude body1="forearm_link" body2="tool_mount"/>
    <exclude body1="upper_arm_link" body2="tool_mount"/>
    <exclude body1="shoulder_link" body2="tool_mount"/>
  </contact>
</mujoco>
"""


def build_open_gripper_mask() -> np.ndarray:
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(mask, _RIGHT_FINGER_POLY, 1)
    cv2.fillConvexPoly(mask, _LEFT_FINGER_POLY, 1)
    return mask.astype(bool)


_OPEN_GRIPPER_MASK = build_open_gripper_mask()


# ---------------------------------------------------------------------------
# Survey frames & fixture estimation
# ---------------------------------------------------------------------------

@dataclass
class SurveyFrame:
    name: str
    step: int
    q: np.ndarray
    rgb: np.ndarray
    cam: tuple[np.ndarray, np.ndarray, float]
    gripper_mask: np.ndarray


@dataclass
class FixtureEstimate:
    pose: FixturePose
    seats: dict[str, Seat]
    cost: float
    wall_sec: float
    masks: list[np.ndarray] = field(repr=False)


def segment_cyan_fixture(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mk = ((hsv[..., 0] >= 80) & (hsv[..., 0] <= 112) & (hsv[..., 1] >= 70) & (hsv[..., 2] >= 50)).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mk, connectivity=8)
    out = np.zeros_like(mk)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 200:
            out[labels == i] = 1
    return filled(out)


def estimate_fixture_pose(
    frames: Sequence[SurveyFrame],
    perc_results: Sequence[Any] | None = None,
    spec: dict[str, Any] = FIXTURE_SPEC,
) -> FixtureEstimate:
    """Fit fixture (x, y, yaw) from wrist RGB cyan masks (with YOLO fixture mask fallback)."""
    t0 = time.time()
    masks: list[np.ndarray] = []
    for i, fr in enumerate(frames):
        hsv_mk = segment_cyan_fixture(fr.rgb)
        mk = hsv_mk
        if perc_results is not None and i < len(perc_results):
            lmk = getattr(perc_results[i], "fixture_mask", None)
            fconf = float(getattr(perc_results[i], "fixture_conf", 0.0))
            if lmk is not None and int(lmk.sum()) >= 500:
                lmk_f = filled(lmk)
                if int(hsv_mk.sum()) < 500:
                    mk = lmk_f
                elif fconf >= 0.50:
                    ratio = int(hsv_mk.sum()) / max(1, int(lmk_f.sum()))
                    if ratio < 0.75 or ratio > 1.35:
                        mk = lmk_f
        masks.append(mk)

    rois = []
    for fr, mk in zip(frames, masks):
        if int(mk.sum()) < 500:
            continue
        ys, xs = np.nonzero(mk)
        pad = 36
        x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)
        y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
        care = ~fr.gripper_mask
        rois.append((mk[y0:y1, x0:x1], care[y0:y1, x0:x1], fr.cam, (x0, y0, x1, y1)))

    if not rois:
        pose = FixturePose(FIXTURE_ORIGIN[0], FIXTURE_ORIGIN[1], NOMINAL_YAW)
        return FixtureEstimate(pose=pose, seats=seats_for(spec, pose), cost=1.0, wall_sec=time.time() - t0, masks=masks)

    x_nom, y_nom, yaw_nom = FIXTURE_ORIGIN[0], FIXTURE_ORIGIN[1], NOMINAL_YAW
    max_dxy = 0.12
    max_dyaw = math.radians(35.0)

    def _out_of_bounds(p: np.ndarray) -> bool:
        return (
            abs(float(p[0]) - x_nom) > max_dxy
            or abs(float(p[1]) - y_nom) > max_dxy
            or abs(float(p[2]) - yaw_nom) > max_dyaw
        )

    def cost_1x(p: np.ndarray) -> float:
        if _out_of_bounds(p):
            return 2.0
        R = Rz(float(p[2])).T
        t = [float(p[0]), float(p[1]), 0.0]
        pts = [P @ R + t for P in _FIXTURE_PIECES]
        return sum(1.0 - iou(hulls_roi_1x(pts, c, bb), o, k) for o, k, c, bb in rois) / len(rois)

    def cost_2x(p: np.ndarray) -> float:
        if _out_of_bounds(p):
            return 2.0
        R = Rz(float(p[2])).T
        t = [float(p[0]), float(p[1]), 0.0]
        pts = [P @ R + t for P in _FIXTURE_PIECES]
        return sum(1.0 - iou(hulls_roi(pts, c, bb), o, k) for o, k, c, bb in rois) / len(rois)

    best = None
    for dyaw in np.radians([-24, -16, -8, 0, 8, 16, 24]):
        p0 = [x_nom, y_nom, yaw_nom + float(dyaw)]
        c_val = cost_1x(np.array(p0))
        if best is None or c_val < best[0]:
            best = (c_val, p0)

    bounds = [(x_nom - max_dxy, x_nom + max_dxy), (y_nom - max_dxy, y_nom + max_dxy), (yaw_nom - max_dyaw, yaw_nom + max_dyaw)]
    res1 = minimize(cost_1x, best[1], method="Powell", bounds=bounds, options={"xtol": 5e-4, "ftol": 1e-4, "maxfev": 120})
    res = minimize(cost_2x, res1.x, method="Powell", bounds=bounds, options={"xtol": 1e-4, "ftol": 1e-5, "maxfev": 70})
    pose = FixturePose(float(res.x[0]), float(res.x[1]), float(res.x[2]))
    return FixtureEstimate(
        pose=pose,
        seats=seats_for(spec, pose),
        cost=float(res.fun),
        wall_sec=time.time() - t0,
        masks=masks,
    )


# ---------------------------------------------------------------------------
# Pure-RGB part discovery + 3D multi-view fitting (NO pclasses cheat!)
# ---------------------------------------------------------------------------

@dataclass
class DiscoveredPart:
    name: str
    part_class: str
    state: str
    pos: np.ndarray
    rot: np.ndarray
    cost: float
    views_used: list[str]
    conf: float


def _approx_part_z(part_class: str, state: str) -> float:
    if part_class.startswith("bolt"):
        return 0.038 if state in ("leaning", "standing") else 0.016
    if part_class.startswith("nut"):
        return 0.022 if state in ("edge", "on_edge") else 0.012
    if part_class.startswith("washer"):
        return 0.003
    return 0.008


def _part_family(part_class: str) -> str:
    if part_class.startswith("bolt"):
        return "bolt"
    if part_class.startswith("nut"):
        return "nut"
    if part_class.startswith("washer"):
        return "washer"
    return "clutter"


def _yaw_grid_for(shape: str, state: str) -> tuple[int, float]:
    if shape == "washer":
        return 1, 2.0 * math.pi
    if shape == "nut":
        if state == "flat":
            return 6, math.pi / 3.0
        return 8, math.pi
    return 12, 2.0 * math.pi


def is_floating_lean(x: float, y: float, fixture_pose: FixturePose) -> bool:
    """Reject physically impossible mid-air 'leaning' bolt fits far from the fixture block.
    Real leaning bolts rest against the fixture wall (d_fix <= 55 mm); >120 mm is a misread standing bolt."""
    if os.environ.get("RC_NO_FLOAT_LEAN", "1") == "0":
        return False
    from policy.posefit import task_router as _tr
    tid = getattr(_tr, "_RING2_TASK_ID", None)
    allowed = os.environ.get("RC_NO_FLOAT_LEAN_TASKS", "4").strip()
    if tid is not None and allowed != "*" and tid not in {s.strip() for s in allowed.split(",") if s.strip()}:
        return False
    loc = fixture_pose.to_local(np.array([float(x), float(y)], dtype=float))
    d_fix = math.hypot(max(abs(float(loc[0])) - 0.125, 0.0), max(abs(float(loc[1])) - 0.115, 0.0))
    return d_fix > 0.12


def discover_and_fit_parts(
    frames: Sequence[SurveyFrame],
    perc_results: Sequence[Any],
    fixture_est: FixtureEstimate,
    min_px: int = 25,
    instruction: str = "",
) -> list[DiscoveredPart]:
    """Pure RGB part discovery across wrist survey frames + 3D silhouette pose fitting."""
    # 1. Gather valid detections per frame with 3D table-plane ray projections
    frame_dets: list[list[dict[str, Any]]] = []
    frame_occluders: list[np.ndarray] = []

    for i, (fr, res) in enumerate(zip(frames, perc_results)):
        fmk = fixture_est.masks[i] if i < len(fixture_est.masks) else res.fixture_mask
        all_parts_mask = np.zeros((H, W), dtype=bool)
        dets_i: list[dict[str, Any]] = []
        for det in res.parts:
            all_parts_mask |= det.mask
            clean = det.mask & ~fr.gripper_mask
            area = int(clean.sum())
            if area < min_px:
                continue
            # Reject false positives wholly inside the fixture silhouette
            if fmk.any() and float((clean & fmk).sum()) / area > 0.90:
                continue
            ys, xs = np.nonzero(clean)
            z_est = _approx_part_z(det.part_class, det.resting_state)
            xy_ray = ray_table([float(xs.mean()), float(ys.mean())], fr.cam, z_est)
            # Sanity bounds: must lie on the table workspace
            if not (0.20 <= xy_ray[0] <= 1.25 and -0.65 <= xy_ray[1] <= 0.65):
                continue
            dets_i.append({
                "frame_idx": i,
                "det": det,
                "mask": det.mask,
                "area": area,
                "xy_ray": xy_ray,
                "family": _part_family(det.part_class),
            })
        frame_dets.append(dets_i)
        frame_occluders.append(fr.gripper_mask | fmk | all_parts_mask)

    # 2. Cross-view clustering by 3D table-plane ray proximity (highest-conf detections seed clusters)
    all_items = [item for sub in frame_dets for item in sub]
    all_items.sort(key=lambda d: (d["family"] != "clutter", float(d["det"].conf) * math.sqrt(d["area"])), reverse=True)

    clusters: list[dict[str, Any]] = []
    for item in all_items:
        best_c = None
        best_dist = 1e9
        for cl in clusters:
            if item["frame_idx"] in cl["by_frame"]:
                continue
            dist = float(np.linalg.norm(item["xy_ray"] - cl["xy_mean"]))
            same_fam = (item["family"] == cl["family"])
            thresh = 0.065 if same_fam else 0.030
            if dist < thresh and dist < best_dist:
                best_dist = dist
                best_c = cl
        if best_c is not None:
            best_c["by_frame"][item["frame_idx"]] = item
            pts = [it["xy_ray"] for it in best_c["by_frame"].values()]
            best_c["xy_mean"] = np.mean(pts, axis=0)
        else:
            clusters.append({
                "family": item["family"],
                "xy_mean": item["xy_ray"].copy(),
                "by_frame": {item["frame_idx"]: item},
            })

    # 3. For each cluster, resolve class & state and run multi-view 3D silhouette fit
    discovered: list[DiscoveredPart] = []
    class_counts: dict[str, int] = {}
    clutter_clusters: list[tuple[list[np.ndarray], list[np.ndarray], list[Any], list[str], float]] = []
    cluster_fit_data: dict[str, tuple[list[np.ndarray], list[np.ndarray], list[Any], list[str], float]] = {}

    def _fit_candidates_for(
        obs_l: Sequence[np.ndarray],
        cares_l: Sequence[np.ndarray],
        cams_l: Sequence[Any],
        classes_to_try: Sequence[str],
        states_to_try: Sequence[str],
    ):
        best_local = None
        for pcls in classes_to_try:
            spec = KIT_SPECS[pcls]
            pieces = _PART_PIECES_CACHE[pcls]
            templates = canonical_resting_templates(spec, pieces, fixture_est.pose, states=states_to_try)
            for st_name, z0, R0 in templates:
                ya, yp = _yaw_grid_for(spec.shape, st_name)
                x, y, yaw, cst, _ = fit_part(obs_l, cares_l, cams_l, pieces, z0, R0, yaw_angles=ya, yaw_period=yp)
                if st_name == "leaning" and is_floating_lean(x, y, fixture_est.pose):
                    continue
                if best_local is None or cst < best_local[0]:
                    best_local = (cst, pcls, st_name, np.array([x, y, z0], dtype=float), Rz(yaw) @ R0)
        return best_local

    for cl in clusters:
        items = list(cl["by_frame"].values())
        # Weighted class vote
        cls_votes: dict[str, float] = {}
        state_votes: dict[str, float] = {}
        for it in items:
            w = float(it["det"].conf) * math.sqrt(float(it["area"]))
            c_name = it["det"].part_class
            s_name = it["det"].resting_state
            cls_votes[c_name] = cls_votes.get(c_name, 0.0) + w
            state_votes[s_name] = state_votes.get(s_name, 0.0) + w

        top_cls = max(cls_votes, key=cls_votes.get)
        top_state = max(state_votes, key=state_votes.get)
        max_conf = max(float(it["det"].conf) for it in items)

        # Prepare multi-view masks, cares, cams
        obs, cares, cams, used = [], [], [], []
        for fidx, it in sorted(cl["by_frame"].items()):
            mk = it["mask"]
            care = ~(frame_occluders[fidx] & ~mk)
            obs.append(filled(mk))
            cares.append(care)
            cams.append(frames[fidx].cam)
            used.append(frames[fidx].name)

        if not obs:
            continue

        # Hold clutter clusters in reserve in case a small kit part (e.g. nut_m24) was labeled clutter
        if top_cls == "clutter" or top_cls not in KIT_SPECS:
            clutter_clusters.append((obs, cares, cams, used, max_conf))
            continue

        # Build candidate classes: voted class first, plus any other kit class seen in cluster
        fam = _part_family(top_cls)
        seen_kit = [c for c in sorted(cls_votes, key=cls_votes.get, reverse=True) if c in KIT_SPECS and c != "clutter"]
        cand_classes = list(dict.fromkeys(seen_kit))

        # Candidate resting states based on YOLO prediction
        if fam == "bolt":
            if top_state == "lying":
                primary_states = ("lying",)
                fallback_states = ("leaning", "standing")
            elif top_state == "leaning":
                primary_states = ("leaning", "standing", "lying")
                fallback_states = ()
            else:
                primary_states = ("standing", "leaning", "lying")
                fallback_states = ()
        elif fam == "nut":
            if top_state == "flat":
                primary_states = ("flat",)
                fallback_states = ("on_edge",)
            else:
                primary_states = ("on_edge", "flat")
                fallback_states = ()
        else:
            primary_states = ("flat",)
            fallback_states = ()

        best = _fit_candidates_for(obs, cares, cams, cand_classes, primary_states)
        # If cost is high, also check fallback resting states
        if best is not None and best[0] > 0.28 and fallback_states:
            alt = _fit_candidates_for(obs, cares, cams, [best[1]], fallback_states)
            if alt is not None and alt[0] < best[0]:
                best = alt
        # If cost is still high and family has multiple sizes, check all sizes in family
        if best is not None and best[0] > 0.30 and fam in PRIMARY_KIT_CLASSES:
            other_sizes = [c for c in PRIMARY_KIT_CLASSES[fam] if c not in cand_classes]
            if other_sizes:
                alt = _fit_candidates_for(obs, cares, cams, other_sizes, primary_states)
                if alt is not None and alt[0] < best[0] - 0.04:
                    best = alt

        if best is None:
            continue

        cst, fit_cls, fit_state, est_pos, est_rot = best
        idx = class_counts.get(fit_cls, 0)
        class_counts[fit_cls] = idx + 1
        name = f"{fit_cls}_{idx}"
        discovered.append(
            DiscoveredPart(
                name=name,
                part_class=fit_cls,
                state=fit_state,
                pos=est_pos,
                rot=est_rot,
                cost=float(cst),
                views_used=used,
                conf=max_conf,
            )
        )
        cluster_fit_data[name] = (obs, cares, cams, used, max_conf)

    # 4. Instruction-guided 3D geometric recovery if a requested shape (e.g. nut) was labeled clutter
    #    or misclassified as another shape (e.g. on-edge nut -> bolt) by YOLO.
    inst_l = instruction.lower()
    needed_shapes = [
        sh for sh in ("nut", "washer", "bolt")
        if (sh in inst_l) and not any(KIT_SPECS[d.part_class].shape == sh for d in discovered)
    ]
    for sh in needed_shapes:
        cand_cls = PRIMARY_KIT_CLASSES[sh]
        states = ("flat", "on_edge") if sh == "nut" else (("flat",) if sh == "washer" else ("lying", "leaning", "standing"))
        # 4a. Try clutter-labeled clusters first
        best_clut = None
        for ci, (obs, cares, cams, used, mconf) in enumerate(clutter_clusters):
            fit = _fit_candidates_for(obs, cares, cams, cand_cls, states)
            if fit is not None and (best_clut is None or fit[0] < best_clut[0]):
                best_clut = (fit[0], ci, fit, used, mconf)
        if best_clut is not None and best_clut[0] < 0.42:
            cst, ci, (_, fit_cls, fit_state, est_pos, est_rot), used, mconf = best_clut
            clutter_clusters.pop(ci)
            idx = class_counts.get(fit_cls, 0)
            class_counts[fit_cls] = idx + 1
            discovered.append(
                DiscoveredPart(
                    name=f"{fit_cls}_{idx}",
                    part_class=fit_cls,
                    state=fit_state,
                    pos=est_pos,
                    rot=est_rot,
                    cost=float(cst),
                    views_used=used,
                    conf=mconf,
                )
            )
            continue

        # 4b. If still missing, test any duplicate-class discovered parts (e.g. 2x bolt_m24x70 when nut is missing)
        best_re = None
        for di, dp in enumerate(discovered):
            # class_counts allocates unique names; earlier relabels change the live inventory.
            if sum(p.part_class == dp.part_class for p in discovered) < 2:
                continue
            obs, cares, cams, used, mconf = cluster_fit_data[dp.name]
            fit = _fit_candidates_for(obs, cares, cams, cand_cls, states)
            if fit is not None and (best_re is None or fit[0] < best_re[0]):
                best_re = (fit[0], di, fit, used, mconf)
        if best_re is not None and best_re[0] < 0.42:
            cst, di, (_, fit_cls, fit_state, est_pos, est_rot), used, mconf = best_re
            idx = class_counts.get(fit_cls, 0)
            class_counts[fit_cls] = idx + 1
            discovered[di] = DiscoveredPart(
                name=f"{fit_cls}_{idx}",
                part_class=fit_cls,
                state=fit_state,
                pos=est_pos,
                rot=est_rot,
                cost=float(cst),
                views_used=used,
                conf=mconf,
            )

    return discovered


# ---------------------------------------------------------------------------
# Duck-typed proxies for GeneralController & task_router
# ---------------------------------------------------------------------------

@dataclass
class _TaskPartProxy:
    name: str
    part: PartSpec


@dataclass
class _TaskProxy:
    parts: tuple[_TaskPartProxy, ...]
    instruction: str


@dataclass
class _EpisodeProxy:
    instruction: str


# ---------------------------------------------------------------------------
# OfflineEnvAdapter (zero-shortcut env for SafeArm & GeneralController)
# ---------------------------------------------------------------------------

class OfflineEnvAdapter:
    """Zero-shortcut offline environment adapter driven exclusively by `obs`."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_string(_build_standalone_mjcf())
        self.data = mujoco.MjData(self.model)
        self._jacp = np.zeros((3, self.model.nv))

        self.tip: int = self.model.site("gripperframe").id
        self.base_id: int = self.model.body("base_link").id
        self.flange_id: int = self.model.body("flange").id
        self.cam_id: int = self.model.camera("wrist").id
        self.fixture_mocap: int = int(self.model.body_mocapid[self.model.body("fixture").id])
        self.f_wrist: float = 0.5 * H / math.tan(math.radians(float(self.model.cam_fovy[self.cam_id])) / 2.0)

        self.grip_qadr: int = int(self.model.jnt_qposadr[self.model.joint("gripper_opening_joint").id])
        self.grip_closed_q: float = 0.0
        self.grip_open_q: float = 1.0

        self.target: np.ndarray = HOME_Q.copy()
        self.fixture_pose: FixturePose = NOMINAL_POSE
        self.seats: dict[str, Seat] = seats_for(FIXTURE_SPEC, NOMINAL_POSE)
        self._parts: dict[str, _TaskPartProxy] = {}
        self.task: _TaskProxy = _TaskProxy(parts=(), instruction="")
        self.episode: _EpisodeProxy = _EpisodeProxy(instruction="")
        self.active_clutter: tuple[str, ...] = ()

        # Estimated resting poses & rigid held-part tracking
        self._part_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._held_part: str | None = None
        self._held_local: tuple[np.ndarray, np.ndarray] | None = None  # (p_in_hand, R_hand_part)
        self._pre_grasp_pose: tuple[np.ndarray, np.ndarray] | None = None
        self._prev_grip_cmd: float = 1.0
        self._closed_steps: int = 0
        self._last_released_part: str | None = None

        self.reset_state(HOME_Q, "")

    def reset_state(self, q0: Sequence[float], instruction: str) -> None:
        self.target = np.asarray(q0, dtype=float).copy()
        self.data.qpos[:NUM_JOINTS] = self.target
        self.data.qvel[:NUM_JOINTS] = 0.0
        self.data.qpos[self.grip_qadr] = 1.0
        self._set_fixture_pose(NOMINAL_POSE)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

        self._parts = {}
        self.task = _TaskProxy(parts=(), instruction=instruction)
        self.episode = _EpisodeProxy(instruction=instruction)
        self.active_clutter = ()
        self._part_poses = {}
        self._held_part = None
        self._held_local = None
        self._pre_grasp_pose = None
        self._prev_grip_cmd = 1.0
        self._closed_steps = 0
        self._last_released_part = None

    def _set_fixture_pose(self, pose: FixturePose) -> None:
        self.fixture_pose = pose
        self.seats = seats_for(FIXTURE_SPEC, pose)
        self.data.mocap_pos[self.fixture_mocap] = [pose.x, pose.y, 0.0]
        self.data.mocap_quat[self.fixture_mocap] = pose.quat()

    def set_scene(
        self,
        instruction: str,
        fixture_est: FixtureEstimate,
        discovered_parts: Sequence[DiscoveredPart],
    ) -> None:
        self._set_fixture_pose(fixture_est.pose)
        mujoco.mj_kinematics(self.model, self.data)
        self.episode = _EpisodeProxy(instruction=instruction)
        proxies = []
        self._parts = {}
        self._part_poses = {}
        for dp in discovered_parts:
            tp = _TaskPartProxy(name=dp.name, part=KIT_SPECS[dp.part_class])
            self._parts[dp.name] = tp
            self._part_poses[dp.name] = (dp.pos.copy(), dp.rot.copy())
            proxies.append(tp)
        self.task = _TaskProxy(parts=tuple(proxies), instruction=instruction)

    # ------------------------------------------------------------------ FK helpers
    def update_from_obs(self, obs: dict[str, Any]) -> None:
        proprio = obs["proprio"]
        self.data.qpos[:NUM_JOINTS] = np.asarray(proprio["joint_pos"], dtype=float)
        self.data.qvel[:NUM_JOINTS] = np.asarray(proprio["joint_vel"], dtype=float)
        self.data.qpos[self.grip_qadr] = float(proprio["gripper"])
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

        # Verify held-part grasp didn't miss after jaws finished closing
        if self._held_part is not None and self._closed_steps >= 14:
            if float(proprio["gripper"]) < GRASP_MIN_OPENING:
                # Jaws closed empty -> unlatch and restore pre-grasp table pose
                if self._pre_grasp_pose is not None:
                    self._part_poses[self._held_part] = (
                        self._pre_grasp_pose[0].copy(),
                        self._pre_grasp_pose[1].copy(),
                    )
                self._held_part = None
                self._held_local = None
                self._pre_grasp_pose = None

    def wrist_cam(self, q: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, float]:
        if q is not None:
            saved = self.data.qpos[:NUM_JOINTS].copy()
            self.data.qpos[:NUM_JOINTS] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_camlight(self.model, self.data)
            R = self.data.cam_xmat[self.cam_id].reshape(3, 3).copy()
            t = self.data.cam_xpos[self.cam_id].copy()
            self.data.qpos[:NUM_JOINTS] = saved
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_camlight(self.model, self.data)
            return R, t, self.f_wrist
        R = self.data.cam_xmat[self.cam_id].reshape(3, 3).copy()
        t = self.data.cam_xpos[self.cam_id].copy()
        return R, t, self.f_wrist

    def gripper_mask(self) -> np.ndarray:
        return _OPEN_GRIPPER_MASK

    def flange_pos(self, q: np.ndarray) -> np.ndarray:
        saved = self.data.qpos[:NUM_JOINTS].copy()
        self.data.qpos[:NUM_JOINTS] = q
        mujoco.mj_kinematics(self.model, self.data)
        pos = self.data.xpos[self.flange_id].copy()
        self.data.qpos[:NUM_JOINTS] = saved
        mujoco.mj_kinematics(self.model, self.data)
        return pos

    def flange_speed(self, q: np.ndarray, dq: np.ndarray, dt: float = CONTROL_DT) -> float:
        saved = self.data.qpos[:NUM_JOINTS].copy()
        self.data.qpos[:NUM_JOINTS] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacBody(self.model, self.data, self._jacp, None, self.flange_id)
        spd = float(np.linalg.norm(self._jacp[:, :NUM_JOINTS] @ dq)) / dt
        self.data.qpos[:NUM_JOINTS] = saved
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return spd

    def safe_survey_step(self, q_cur: np.ndarray, q_target: np.ndarray) -> np.ndarray:
        dq = np.clip(q_target - q_cur, -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
        j3_next = float(np.clip(q_cur[2] + dq[2], SURVEY_SAFE_J3_RANGE[0], SURVEY_SAFE_J3_RANGE[1]))
        dq[2] = j3_next - q_cur[2]
        v = self.flange_speed(q_cur + dq, dq)
        if v > SURVEY_MAX_FLANGE_SPEED:
            dq = dq * (SURVEY_MAX_FLANGE_SPEED / v) * 0.98
        f_next = self.flange_pos(q_cur + dq)
        if f_next[1] >= SURVEY_MAX_FLANGE_Y:
            return np.zeros(NUM_JOINTS)
        return dq

    # ------------------------------------------------------------------ Action & held-part tracking
    def _hand_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.data.site_xpos[self.tip].copy(),
            self.data.site_xmat[self.tip].reshape(3, 3).copy(),
        )

    def _project_to_table_flat(self, part_id: str, pos: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        part = self._parts[part_id].part
        pieces = _PART_PIECES_CACHE[part.part_id]
        if part.shape == "bolt":
            z_lying, R_lying = _bolt_lying_pose(np.vstack(pieces))
            ax = rot[:, 0]
            yaw = math.atan2(float(ax[1]), float(ax[0]))
            return np.array([float(pos[0]), float(pos[1]), z_lying], dtype=float), Rz(yaw) @ R_lying
        if part.shape == "nut":
            z_flat = 0.5 * part.thickness
            # Preserve horizontal flat normal if available
            yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
            return np.array([float(pos[0]), float(pos[1]), z_flat], dtype=float), Rz(yaw)
        return np.array([float(pos[0]), float(pos[1]), 0.5 * part.thickness], dtype=float), np.eye(3)

    def _grip_y_offset(self, pid: str | None = None) -> float:
        tid = getattr(self, "task_id", None)
        ids = [a.strip() for a in os.environ.get("RC_GRIP_Y_TASKS", "off").split(",") if a.strip()]
        if not (tid is None or "*" in ids or str(tid) in ids):
            return 0.0
        if pid is not None and pid in self._parts and os.environ.get("RC_GRIP_Y_BOLTS", "0") != "1":
            if self._parts[pid].part.shape == "bolt":
                return 0.0
        return float(os.environ.get("RC_GRIP_Y_M", "0.00070"))

    def _latch_nearest_part(self) -> None:
        if not self._part_poses:
            return
        hand_pos, hand_rot = self._hand_pose()
        # Open fingertips sit ~OPEN_TIP_DEPTH along hand +z (approach axis)
        pinch_world = hand_pos + OPEN_TIP_DEPTH * hand_rot[:, 2]
        best_id = None
        best_dist = 0.085
        for pid, (ppos, _prot) in self._part_poses.items():
            d = float(np.linalg.norm(ppos[:2] - pinch_world[:2]))
            dz = abs(float(ppos[2] - pinch_world[2]))
            if d < best_dist and dz < 0.085:
                best_dist = d
                best_id = pid
        if best_id is None:
            return
        ppos, prot = self._part_poses[best_id]
        p_local = hand_rot.T @ (ppos - hand_pos)
        R_local = hand_rot.T @ prot
        # Parallel jaws center the grasped part laterally along hand +y when grasping from above
        if hand_rot[2, 2] < -0.7:
            p_local[1] = self._grip_y_offset(best_id)
        self._held_part = best_id
        self._held_local = (p_local, R_local)
        self._pre_grasp_pose = (ppos.copy(), prot.copy())

    def on_action_step(self, dq: np.ndarray, grip_cmd: float, advance_sim_q: bool = False) -> np.ndarray:
        """Record a single commanded step, updating `self.target` and held-part latch state."""
        dq_clamped = np.clip(np.asarray(dq, dtype=float), -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
        # Joint limits match ur12e.xml
        lo = np.array([-6.28319, -6.28319, -2.7925268, -6.28319, -6.28319, -6.28319])
        hi = -lo
        self.target = np.clip(self.target + dq_clamped, lo, hi)

        # Track grasp / release transitions
        if grip_cmd < 0.5:
            if self._prev_grip_cmd >= 0.5:
                self._closed_steps = 0
                self._latch_nearest_part()
            self._closed_steps += 1
            if (self._closed_steps == 8 and self._held_part is not None and self._pre_grasp_pose is not None
                    and self._held_part in self._parts and self._parts[self._held_part].part.shape == "nut"):
                hand_pos, hand_rot = self._hand_pose()
                ppos, prot = self._pre_grasp_pose
                if hand_rot[2, 2] < -0.85 and abs(float(prot[2, 2])) > 0.85:
                    p_local = hand_rot.T @ (ppos - hand_pos)
                    p_local[1] = self._grip_y_offset(self._held_part)
                    self._held_local = (p_local, hand_rot.T @ prot)
        else:
            if self._prev_grip_cmd < 0.5 and self._held_part is not None:
                # Released held part: store table-projected pose as prior
                pid = self._held_part
                cur_pos, cur_rot = self.part_pose(pid)
                self._part_poses[pid] = self._project_to_table_flat(pid, cur_pos, cur_rot)
                self._last_released_part = pid
                self._held_part = None
                self._held_local = None
                self._pre_grasp_pose = None
            self._closed_steps = 0
        self._prev_grip_cmd = float(grip_cmd)

        if advance_sim_q:
            # Smooth predicted joint state inside an action_chunk rollout
            self.data.qpos[:NUM_JOINTS] = self.target.copy()
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)

        return dq_clamped

    def refit_part_from_wrist(self, part_id: str, rgb: np.ndarray, perc: Any) -> bool:
        """1-frame wrist RGB re-fit (e.g. after lay-down) to update lying/flat part pose."""
        if part_id not in self._parts or perc is None:
            return False
        part = self._parts[part_id].part
        prior_pos, prior_rot = self._part_poses[part_id]
        cam = self.wrist_cam()
        gmask = self.gripper_mask()
        res = perc.predict(rgb)

        fmk = segment_cyan_fixture(rgb)
        if not fmk.any():
            fmk = res.fixture_mask
        all_parts = np.zeros((H, W), dtype=bool)
        for d in res.parts:
            all_parts |= d.mask

        # Find detection matching family closest to prior_pos
        best_det = None
        best_dist = 0.14
        z_approx = _approx_part_z(part.part_id, "lying" if part.shape == "bolt" else "flat")
        for det in res.parts:
            if _part_family(det.part_class) != part.shape:
                continue
            clean = det.mask & ~gmask
            if int(clean.sum()) < 45:
                continue
            ys, xs = np.nonzero(clean)
            xy = ray_table([float(xs.mean()), float(ys.mean())], cam, z_approx)
            dist = float(np.linalg.norm(xy - prior_pos[:2]))
            if dist < best_dist:
                best_dist = dist
                best_det = det

        if best_det is None:
            return False

        mk = best_det.mask
        care = ~((gmask | fmk | all_parts) & ~mk)
        pieces = _PART_PIECES_CACHE[part.part_id]
        state = ("lying",) if part.shape == "bolt" else ("flat",)
        templates = canonical_resting_templates(part, pieces, self.fixture_pose, states=state)
        if not templates:
            return False
        st_name, z0, R0 = templates[0]
        ya, yp = _yaw_grid_for(part.shape, st_name)
        x, y, yaw, cst, _ = fit_part([filled(mk)], [care], [cam], pieces, z0, R0, yaw_angles=ya, yaw_period=yp)
        if cst < 0.45:
            self._part_poses[part_id] = (np.array([x, y, z0], dtype=float), Rz(yaw) @ R0)
            return True
        return False

    # ------------------------------------------------------------------ TabletopEnv duck-typed API
    def part_pose(self, name: str, data: Any = None) -> tuple[np.ndarray, np.ndarray]:
        if name == self._held_part and self._held_local is not None:
            hand_pos, hand_rot = self._hand_pose()
            p_local, R_local = self._held_local
            return hand_pos + hand_rot @ p_local, hand_rot @ R_local
        pos, rot = self._part_poses[name]
        return pos.copy(), rot.copy()

    def bolt_points(self, name: str, data: Any = None) -> dict[str, np.ndarray]:
        pos, rot = self.part_pose(name, data)
        part = self._parts[name].part
        axis = rot[:, 0]
        return {
            "head": pos + axis * part.head_local_x,
            "under_head": pos + axis * part.under_head_x,
            "tip": pos + axis * part.tip_x,
            "axis": axis,
            "centre": pos,
        }
