"""Camera-only perception: which part is where, and where the fixture is.

Two small models (Ultralytics YOLO, trained on simulator renders with exact labels, natalie/perception):
  part detector   instance segmentation, one class per kit part + fixture
  seat detector   pose model: the fixture with 11 keypoints (7 seat mouths + 4 footprint corners)
Pixels become world points by intersecting the camera ray with the plane at the point's known height.
The wrist camera's pose is exact (from the joints); the side cameras only have nominal poses and can be a
few cm off in judged runs, so wrist measurements are preferred and side ones are weighted down.
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field

import numpy as np

from .geometry import (CELL, KEYPOINTS, Camera, calibrate_camera, fit_fixture_pose, fixture_to_world,
                       keypoint_local3, keypoints_world, side_camera)

PART_IDS = tuple(CELL["parts"])
SIDE_WEIGHT = 0.15  # side-camera evidence counts this much against one wrist measurement


def decode_jpeg(b64: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))


@dataclass
class Instance:
    camera: str
    part_id: str
    conf: float
    mask: np.ndarray            # bool HxW
    centroid: np.ndarray        # pixel (u, v)
    axis_px: np.ndarray         # unit image direction of the mask's long axis
    length_px: float
    px: int


@dataclass
class PartEstimate:
    part_id: str
    xy: np.ndarray              # world xy of the part centre on its resting plane
    axis_xy: np.ndarray         # unit world xy of the long axis (bolts); arbitrary for round parts
    source: str                 # which camera measured it
    conf: float
    candidates: list = field(default_factory=list)
    head_known: bool = False    # bolts: axis_xy points from tip to head
    flat_yaw: float | None = None  # nuts: world yaw of one flat's outward normal (mod 60 deg)
    pose: str | None = None     # bolts: "lying" | "standing" | "leaning" (None: not classified)
    head_xyz: np.ndarray | None = None  # bolts: world head centre, when a strategy needs 3D
    tip_xyz: np.ndarray | None = None   # bolts: world tip, when a strategy needs 3D
    head_px: np.ndarray | None = None   # bolts: head centre pixel in `camera`
    tip_px: np.ndarray | None = None    # bolts: shank end pixel in `camera`
    camera: object = None               # the geometry.Camera the pixels belong to (exact wrist or calibrated side)
    seen_from: np.ndarray | None = None  # that camera's world xy


def part_rest_height(part_id: str) -> float:
    """Height above the table of the part's centre when lying flat (the plane its pixels are cast onto)."""
    p = CELL["parts"][part_id]
    if p["shape"] == "bolt":
        return 0.5 * p["diameter"]
    if p["shape"] == "nut":
        return 0.5 * p["thickness"]
    return 0.5 * max(p.get("thickness") or 0.003, 0.003)


class Perception:
    def __init__(self, part_weights: str, seat_weights: str | None, device: str | None = None):
        from ultralytics import YOLO
        self.parts = YOLO(part_weights)
        self.seats = YOLO(seat_weights) if seat_weights else None
        self.device = device

    # ------------------------------------------------------------------ raw detections
    def detect_parts(self, img: np.ndarray, camera: str, conf: float = 0.25) -> list[Instance]:
        r = self.parts.predict(img, imgsz=self.parts.overrides.get("imgsz", 640), conf=conf, retina_masks=True, verbose=False, device=self.device)[0]
        out = []
        if r.masks is None:
            return out
        for i, (c, cf) in enumerate(zip(r.boxes.cls.tolist(), r.boxes.conf.tolist())):
            name = r.names[int(c)]
            if name == "fixture":
                continue
            m = r.masks.data[i].cpu().numpy() > 0.5
            ys, xs = np.nonzero(m)
            if len(xs) < 8:
                continue
            pts = np.stack([xs, ys], 1).astype(float)
            cen = pts.mean(0)
            _, _, vt = np.linalg.svd(pts - cen, full_matrices=False)
            ax = vt[0]
            out.append(Instance(camera, name, float(cf), m, cen, ax, float(np.ptp(pts @ ax)), int(len(xs))))
        return out

    def detect_seats(self, img: np.ndarray, conf: float = 0.25) -> np.ndarray | None:
        """(11, 3) array of (u, v, confidence) for the fixture keypoints, or None."""
        if self.seats is None:
            return None
        r = self.seats.predict(img, imgsz=640, conf=conf, verbose=False, device=self.device)[0]
        if r.keypoints is None or len(r.keypoints) == 0:
            return None
        best = int(np.argmax(r.boxes.conf.cpu().numpy()))
        xy = r.keypoints.xy[best].cpu().numpy()
        kc = r.keypoints.conf[best].cpu().numpy() if r.keypoints.conf is not None else np.ones(len(xy))
        return np.column_stack([xy, kc])

    # ------------------------------------------------------------------ geometry
    def fixture_pose(self, views: dict[str, np.ndarray], cams: dict[str, Camera], min_conf: float = 0.5,
                     keypoints: dict | None = None):
        """Fixture (x, y, yaw) from keypoints, each cast onto its known height. Uses the wrist view alone
        when it sees at least 4 keypoints (its pose is exact), else every view with sides weighted down."""
        keypoints = keypoints if keypoints is not None else {c: self.detect_seats(img) for c, img in views.items()}
        wrist = keypoints.get("wrist")
        if wrist is not None and int((wrist[:, 2] >= min_conf).sum()) >= 4:
            keypoints = {"wrist": wrist}
        local, world, weight = [], [], []
        for cam_name, kp in keypoints.items():
            if kp is None:
                continue
            for name, (u, v, c) in zip(KEYPOINTS, kp):
                if c < min_conf:
                    continue
                l3 = keypoint_local3(name)
                p = cams[cam_name].to_plane((u, v), float(l3[2]))
                if p is None:
                    continue
                local.append(l3[:2])
                world.append(p[:2])
                weight.append(c * (1.0 if cam_name == "wrist" else SIDE_WEIGHT))
        if len(local) < 3:
            return None
        local, world, weight = map(np.asarray, (local, world, weight))
        pose = fit_fixture_pose(local, world, weight)
        for _ in range(2):  # drop gross outliers (a keypoint on the wrong hole) and refit
            pred = fixture_to_world(np.c_[local, np.zeros(len(local))], *pose)[:, :2]
            err = np.linalg.norm(pred - world, axis=1)
            keep = err < max(0.02, 3 * np.median(err))
            if keep.sum() < 3 or keep.all():
                break
            local, world, weight = local[keep], world[keep], weight[keep]
            pose = fit_fixture_pose(local, world, weight)
        return pose

    def locate(self, inst: Instance, cam: Camera) -> tuple[np.ndarray, np.ndarray] | None:
        """World xy of an instance's centre and its long axis, cast onto its resting plane."""
        z = part_rest_height(inst.part_id)
        c = cam.to_plane(inst.centroid, z)
        half = max(6.0, 0.35 * inst.length_px)
        a = cam.to_plane(inst.centroid - half * inst.axis_px, z)
        b = cam.to_plane(inst.centroid + half * inst.axis_px, z)
        if c is None or a is None or b is None:
            return None
        ax = (b - a)[:2]
        n = np.linalg.norm(ax)
        return c[:2], (ax / n if n > 1e-9 else np.array([1.0, 0.0]))

    def orient(self, inst: Instance, cam: Camera, est: "PartEstimate") -> "PartEstimate":
        """Bolts: point axis_xy at the head (the wider end of the mask). Nuts: yaw of a flat normal, from
        the hexagon outline cast onto the nut's top plane (6-fold angle of the contour about its centre)."""
        p = CELL["parts"][inst.part_id]
        ys, xs = np.nonzero(inst.mask)
        pts = np.stack([xs, ys], 1).astype(float)
        if p["shape"] == "bolt":
            t = (pts - inst.centroid) @ inst.axis_px
            n = (pts - inst.centroid) @ np.array([-inst.axis_px[1], inst.axis_px[0]])
            lo, hi = np.percentile(t, 20), np.percentile(t, 80)
            w_lo = np.ptp(n[t <= lo]) if (t <= lo).sum() > 3 else 0.0
            w_hi = np.ptp(n[t >= hi]) if (t >= hi).sum() > 3 else 0.0
            est.camera, est.seen_from = cam, np.asarray(cam.pos[:2], float)
            if abs(w_hi - w_lo) > 1.0:  # pixels: the head is wider than the shank
                head_px = inst.axis_px if w_hi > w_lo else -inst.axis_px
                th = (pts - inst.centroid) @ head_px     # along the axis, towards the head
                est.head_px = inst.centroid + np.percentile(th, 88) * head_px
                est.tip_px = inst.centroid + np.percentile(th, 1) * head_px
                z = part_rest_height(inst.part_id)
                a = cam.to_plane(inst.centroid, z)
                b = cam.to_plane(inst.centroid + 10 * head_px, z)
                if a is not None and b is not None:
                    d = (b - a)[:2]
                    d = d / (np.linalg.norm(d) + 1e-12)
                    est.axis_xy = d
                    est.head_known = True
        elif p["shape"] == "nut":
            import cv2
            cs, _ = cv2.findContours(inst.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cs:
                c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
                top = p["thickness"]
                w = [cam.to_plane(uv, top) for uv in c]
                w = np.array([x[:2] for x in w if x is not None])
                if len(w) > 12:
                    d = w - w.mean(0)
                    ang = np.arctan2(d[:, 1], d[:, 0])
                    r = np.linalg.norm(d, axis=1)
                    # Vertices stick out furthest: the 6-fold phase of radius-weighted angles gives a vertex.
                    phase = np.angle(np.sum((r - r.mean()) * np.exp(6j * ang)))
                    vertex = phase / 6
                    est.flat_yaw = float(vertex + np.pi / 6)  # a flat normal sits 30 deg from a vertex
        return est

    def find_all(self, part_id: str, views, cams, order=("wrist", "right", "left")) -> list:
        """Every detection of `part_id` in the first view that has any (several when sizes repeat)."""
        for cam_name in order:
            if cam_name not in views:
                continue
            out = []
            for inst in sorted((i for i in self.detect_parts(views[cam_name], cam_name) if i.part_id == part_id),
                               key=lambda i: -i.conf):
                loc = self.locate(inst, cams[cam_name])
                if loc is not None:
                    out.append(self.orient(inst, cams[cam_name], PartEstimate(part_id, loc[0], loc[1], cam_name, inst.conf)))
            if out:
                return out
        return []

    def find(self, part_id: str, views: dict[str, np.ndarray], cams: dict[str, Camera],
             order=("wrist", "right", "left")) -> PartEstimate | None:
        """Best estimate of where `part_id` is: the most confident wrist detection, else a side camera."""
        best = None
        for cam_name in order:
            if cam_name not in views:
                continue
            insts = [i for i in self.detect_parts(views[cam_name], cam_name) if i.part_id == part_id]
            insts.sort(key=lambda i: -i.conf)
            for inst in insts[:1]:
                loc = self.locate(inst, cams[cam_name])
                if loc is None:
                    continue
                est = self.orient(inst, cams[cam_name], PartEstimate(part_id, loc[0], loc[1], cam_name, inst.conf))
                if best is None:
                    best = est
            if best is not None and best.source == "wrist":
                break
        return best


    def calibrate_sides(self, keypoints: dict, fixture, cams: dict[str, Camera], min_conf: float = 0.5,
                        max_reproj_px: float = 6.0) -> dict[str, Camera]:
        """Replace each side camera's nominal pose with this episode's pose, solved (PnP) from the fixture
        keypoints it sees and their 3D positions given the wrist-measured fixture pose."""
        out = dict(cams)
        if fixture is None:
            return out
        P = keypoints_world(*fixture)
        for name in ("left", "right"):
            kp = keypoints.get(name)
            if kp is None or name not in cams:
                continue
            ok = kp[:, 2] >= min_conf
            if ok.sum() < 6:
                continue
            res = calibrate_camera(P[ok], kp[ok, :2], cams[name])
            if res is not None and res[1] <= max_reproj_px:
                out[name] = res[0]
        return out


def nominal_cameras(wrist: Camera) -> dict[str, Camera]:
    return {"wrist": wrist, "left": side_camera("left"), "right": side_camera("right")}
