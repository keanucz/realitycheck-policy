"""Cell geometry shared by the policy and its training-data tools: cameras, fixture, seats.

World frame = the engine's MuJoCo world (table top at z = 0). The policy's proprio is in the robot base
frame, which is the world shifted down by BASE_Z: world = base + [0, 0, BASE_Z].
Cameras follow MuJoCo: looking down -z of the camera frame, x right, y up; image v grows downwards.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
CELL = json.loads((ASSETS / "cell.json").read_text())
W, H = CELL["image_size"]
BASE_Z = float(CELL["base_z"])

# Fixture keypoints the seat detector predicts, in this order.
SEAT_KEYS = ("bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36", "tray")
CORNER_KEYS = ("corner0", "corner1", "corner2", "corner3")
KEYPOINTS = SEAT_KEYS + CORNER_KEYS


class Camera:
    def __init__(self, pos, rot, fovy: float, width: int = W, height: int = H):
        self.pos = np.asarray(pos, float)
        self.rot = np.asarray(rot, float).reshape(3, 3)  # columns: camera x, y, z axes in world
        self.f = (height / 2) / math.tan(math.radians(fovy) / 2)
        self.w, self.h = width, height

    @classmethod
    def from_xyaxes(cls, pos, xyaxes, fovy):
        x = np.asarray(xyaxes[:3], float)
        x /= np.linalg.norm(x)
        y = np.asarray(xyaxes[3:], float)
        y -= x * (x @ y)
        y /= np.linalg.norm(y)
        return cls(pos, np.column_stack([x, y, np.cross(x, y)]), fovy)

    def project(self, p) -> np.ndarray:
        """World points (..., 3) -> pixels (..., 2); points behind the camera give nan."""
        p = np.asarray(p, float)
        rel = (p - self.pos) @ self.rot
        z = -rel[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (self.w - 1) / 2 + self.f * rel[..., 0] / z
            v = (self.h - 1) / 2 - self.f * rel[..., 1] / z
        out = np.stack([u, v], -1)
        out[z <= 1e-6] = np.nan
        return out

    def ray(self, uv) -> np.ndarray:
        """Unit world direction through pixel (u, v)."""
        u, v = float(uv[0]), float(uv[1])
        d = self.rot @ np.array([(u - (self.w - 1) / 2) / self.f, ((self.h - 1) / 2 - v) / self.f, -1.0])
        return d / np.linalg.norm(d)

    def to_plane(self, uv, z: float) -> np.ndarray | None:
        """World point where the ray through (u, v) meets the horizontal plane at height z."""
        d = self.ray(uv)
        if d[2] > -1e-6:
            return None
        return self.pos + d * ((z - self.pos[2]) / d[2])


def side_camera(name: str) -> Camera:
    """Nominal (uncalibrated) side camera: the judged ones are moved by an unknown few cm per episode."""
    c = CELL["side_cameras"][name]
    return Camera.from_xyaxes(c["pos"], c["xyaxes"], c["fovy"])


def _rot2(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


NOMINAL = CELL["fixture_nominal"]


def seat_local(name: str) -> np.ndarray:
    """Seat xy in the fixture frame (from the drawing, which is given at the nominal pose)."""
    xy = np.asarray(CELL["seats_nominal_world"][name]["xy"], float)
    return _rot2(-NOMINAL["yaw"]) @ (xy - [NOMINAL["x"], NOMINAL["y"]])


def corner_local(i: int) -> np.ndarray:
    hx, hy = CELL["half_footprint"]
    return np.array([(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)][i], float)


def keypoint_local3(name: str) -> np.ndarray:
    """Fixture-frame 3D point of a keypoint: seat mouths at their top height, the tray at its floor,
    footprint corners on the table."""
    if name.startswith("corner"):
        return np.r_[corner_local(int(name[-1])), 0.0]
    seat = CELL["seats_nominal_world"][name]
    z = seat["floor_z"] if name == "tray" else seat["top_z"]
    return np.r_[seat_local(name), z]


def fixture_to_world(local3, x: float, y: float, yaw: float) -> np.ndarray:
    local3 = np.asarray(local3, float)
    xy = (local3[..., :2] @ _rot2(yaw).T) + [x, y]
    return np.concatenate([xy, local3[..., 2:3]], -1)


def keypoints_world(x: float, y: float, yaw: float) -> np.ndarray:
    return fixture_to_world(np.stack([keypoint_local3(k) for k in KEYPOINTS]), x, y, yaw)


def fit_fixture_pose(local_xy: np.ndarray, world_xy: np.ndarray, weights=None) -> tuple[float, float, float]:
    """Least-squares 2D rigid fit (yaw, translation) mapping fixture-frame xy onto measured world xy."""
    a, b = np.asarray(local_xy, float), np.asarray(world_xy, float)
    w = np.ones(len(a)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    ca, cb = (w[:, None] * a).sum(0), (w[:, None] * b).sum(0)
    A, B = a - ca, b - cb
    s = (w * (A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0])).sum()
    c = (w * (A[:, 0] * B[:, 0] + A[:, 1] * B[:, 1])).sum()
    yaw = math.atan2(s, c)
    t = cb - _rot2(yaw) @ ca
    return float(t[0]), float(t[1]), yaw


CAMERA_JITTER_POS_M = 0.015 / math.sqrt(3)                # sigma of the engine's +-15 mm per-axis tripod jitter
CAMERA_JITTER_ROT_RAD = math.radians(1.5) / math.sqrt(3)  # sigma of its +-1.5 deg per-axis jitter
KEYPOINT_SIGMA_PX = 4.0                                   # side-view fixture keypoints sit 2-4 px off


def _rodrigues(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def calibrate_camera(points3d, pixels, guess: Camera, weights=None) -> tuple[Camera, float] | None:
    """The camera's actual pose this episode from known 3D points and where they appear.

    The side cameras keep their lens (fovy) but the engine moves them each episode (+-15 mm and +-1.5 deg
    per axis). The fixture keypoints are too few and too clustered for a free PnP: it fits them and then
    puts the parts 25-30 mm off. So this solves for the most likely jitter given the points: reprojection
    error in pixels plus a Gaussian prior on the jitter, starting from the nominal pose. Held-out audit
    (keanudevin/detection-audit, 400 scenes), ground error at the parts: right camera 30 mm nominal, 27 mm
    free PnP, 14 mm with this; left 73 / 20 / 18 mm. Returns the camera and the RMS reprojection error in
    pixels, or None with fewer than 3 points."""
    P = np.asarray(points3d, np.float64).reshape(-1, 3)
    uv = np.asarray(pixels, np.float64).reshape(-1, 2)
    if len(P) < 3:
        return None
    w = np.ones(len(P)) if weights is None else np.sqrt(np.asarray(weights, np.float64).reshape(-1))
    fovy = math.degrees(2 * math.atan((guess.h / 2) / guess.f))

    def cam_of(x):
        return Camera(guess.pos + x[3:], _rodrigues(x[:3]) @ guess.rot, fovy, guess.w, guess.h)

    def resid(x):
        d = cam_of(x).project(P) - uv
        d = np.where(np.isfinite(d), d, 1e3) * w[:, None]
        return np.r_[d.ravel() / KEYPOINT_SIGMA_PX, x[:3] / CAMERA_JITTER_ROT_RAD, x[3:] / CAMERA_JITTER_POS_M]

    x = np.zeros(6)
    for _ in range(20):  # Gauss-Newton with a numerical Jacobian: 6 unknowns
        r = resid(x)
        J = np.empty((len(r), 6))
        for j in range(6):
            dx = np.zeros(6)
            dx[j] = 1e-7
            J[:, j] = (resid(x + dx) - r) / 1e-7
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        x = x + step
        if np.linalg.norm(step) < 1e-10:
            break
    cam = cam_of(x)
    err = float(np.sqrt(np.mean(np.sum((cam.project(P) - uv) ** 2, axis=1))))
    return cam, err
