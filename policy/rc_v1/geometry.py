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


def calibrate_camera(points3d, pixels, guess: Camera, weights=None) -> tuple[Camera, float] | None:
    """The camera's actual pose this episode from known 3D points and where they appear (PnP).

    The side cameras keep their lens (fovy) but are moved a few cm each episode; points whose world
    positions are known exactly (fixture keypoints once the wrist camera has located the fixture, or
    robot points from the joints) pin the pose down. Starts from the nominal pose. Returns the camera and
    the RMS reprojection error in pixels, or None with too few points."""
    import cv2
    P = np.asarray(points3d, np.float64).reshape(-1, 3)
    uv = np.asarray(pixels, np.float64).reshape(-1, 2)
    if len(P) < 4:
        return None
    K = np.array([[guess.f, 0, (guess.w - 1) / 2], [0, guess.f, (guess.h - 1) / 2], [0, 0, 1]], np.float64)
    flip = np.diag([1.0, -1.0, -1.0])            # MuJoCo camera axes (y up, looking down -z) -> OpenCV
    R_wc = (guess.rot @ flip).T
    rvec, _ = cv2.Rodrigues(R_wc)
    tvec = -R_wc @ guess.pos
    ok, rvec, tvec = cv2.solvePnP(P, uv, K, None, rvec.copy(), tvec.reshape(3, 1).copy(),
                                  useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    R_wc, _ = cv2.Rodrigues(rvec)
    pos = (-R_wc.T @ tvec).ravel()
    cam = Camera(pos, R_wc.T @ flip, math.degrees(2 * math.atan((guess.h / 2) / guess.f)), guess.w, guess.h)
    err = float(np.sqrt(np.mean(np.sum((cam.project(P) - uv) ** 2, axis=1))))
    return cam, err
