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
import os
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import (CELL, KEYPOINTS, Camera, calibrate_camera, fit_fixture_pose, fixture_to_world,
                       keypoint_local3, keypoints_world, side_camera)

PART_IDS = tuple(CELL["parts"])
SIDE_WEIGHT = 0.15  # side-camera evidence counts this much against one wrist measurement
CLASSICAL_MIN_CONF = 0.30    # classical fallback: silhouette-fit confidence a part needs to be offered
CLASSICAL_VETO_CONF = 0.60   # ... and to overrule the network's size label for the same physical part
CLASSICAL_SAME_PART = 0.03   # metres: a network and a classical estimate this close are one part
# Pose fix (P1): every bolt takes its resting pose, head and tip from the classical silhouette fit of the same
# physical bolt when that fit is confident; the mask-percentile rule in `orient` is only the fallback.
SILHOUETTE_POSE_MIN_CONF = 0.30   # the fit's confidence needed before its pose replaces the mask rule
SILHOUETTE_WRIST_MIN_CONF = 0.60  # ... and for the wrist view to be preferred over the right view
SILHOUETTE_SAME_VIEW_PX = 4.0     # pixels: the fitted bolt's middle must fall this close to the network's mask
# P3: a detection that sits on a seat of the fixture block is a part already placed, not a candidate for a pick.
SEATED_NEAR_SEAT = 0.025          # metres from a seat mouth's centre, with the detection cast onto the block's top
SEATED_ABOVE_TOP = 0.005          # metres above the top: where the middle of a seated part's visible pixels is
SILHOUETTE_OTHER_VIEW_PX = 12.0   # ... when the fit comes from another camera (side calibration is about 5 mm)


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
    detector: str = "network"           # "classical" when fallback_detect found it (no network involved)
    truncated: bool = False             # classical only: the part is cut by the image border (size less sure)
    mask: np.ndarray | None = None      # the detection's pixels in its own view (bool HxW)
    pose_source: str = "mask"           # bolts: "silhouette" when pose, head and tip come from the silhouette fit


def part_rest_height(part_id: str) -> float:
    """Height above the table of the part's centre when lying flat (the plane its pixels are cast onto)."""
    p = CELL["parts"][part_id]
    if p["shape"] == "bolt":
        return 0.5 * p["diameter"]
    if p["shape"] == "nut":
        return 0.5 * p["thickness"]
    return 0.5 * max(p.get("thickness") or 0.003, 0.003)


# Metric size check of bolt labels. A bolt's silhouette width hardly depends on which way it points: the
# widths of its head and shank, scaled by its depth from the camera, tell the three sizes apart. Per camera,
# a Gaussian in (log head width, log shank width) per size, fitted on the part detector's own masks in
# practice renders it never trained on (perception: natalie/policy-v1 sizecheck; held-out seeds: the
# geometry alone labelled 618 of 723 bolts right, the detector's class 440).
BOLT_SIZES = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100")
RELABEL_MARGIN = 0.5                # log-likelihood the geometry must prefer another size by
# A mask can only look shorter than its bolt (foreshortening), never longer: a smaller size is refused for a
# mask longer than that size ever measured (held-out: wrong relabels 33 -> 1, right labels 622 -> 654 of 723).
BOLT_MAX_LENGTH = {"bolt_m16x50": 0.084, "bolt_m24x70": 0.135}
with open(Path(__file__).resolve().parent / "assets" / "bolt_size_model.json") as _f:
    BOLT_SIZE_MODEL = json.load(_f)   # fitted to part_seg.pt @8488f02; a weights folder may carry its own


def load_size_model(part_weights: str) -> dict:
    """The size model fitted to this detector's masks: bolt_size_model.json next to the weights, else the default."""
    p = Path(part_weights).parent / "bolt_size_model.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return BOLT_SIZE_MODEL


def metric_widths(inst: "Instance", cam: Camera) -> tuple[float, float, float] | None:
    """(shank width, head width, length) of an instance in metres at its depth, or None."""
    p = cam.to_plane(inst.centroid, part_rest_height(inst.part_id))
    if p is None:
        return None
    depth = -float((np.asarray(p) - cam.pos) @ cam.rot[:, 2])
    if depth <= 0:
        return None
    k = depth / cam.f
    ys, xs = np.nonzero(inst.mask)
    pts = np.stack([xs, ys], 1).astype(float)
    t = (pts - inst.centroid) @ inst.axis_px
    n = (pts - inst.centroid) @ np.array([-inst.axis_px[1], inst.axis_px[0]])
    edges = np.linspace(t.min(), t.max(), 11)
    w = [np.ptp(n[(t >= a) & (t <= b)]) + 1 for a, b in zip(edges[:-1], edges[1:]) if ((t >= a) & (t <= b)).sum() > 2]
    if len(w) < 4:
        return None
    return float(np.percentile(w, 25) * k), float(max(w) * k), float((np.ptp(t) + 1) * k)


def checked_size(inst: "Instance", cam: Camera, size_model: dict | None = None) -> str:
    """The instance's part id, with a bolt's size replaced by the one its measured widths fit best, when
    that fit is clearly better. A smaller size is never taken from a mask cut off by the image border."""
    model = (size_model or BOLT_SIZE_MODEL).get(inst.camera)
    if inst.part_id not in BOLT_SIZES or model is None:
        return inst.part_id
    m = metric_widths(inst, cam)
    if m is None or min(m[:2]) <= 0:
        return inst.part_id
    v = np.log([m[1], m[0]])
    ll = {}
    for t, g in model.items():
        dv, cov = v - np.asarray(g["mean"]), np.asarray(g["cov"])
        ll[t] = -0.5 * float(dv @ np.linalg.solve(cov, dv)) - 0.5 * float(np.log(np.linalg.det(cov)))
    best = max(ll, key=ll.get)
    if best == inst.part_id or ll[best] - ll[inst.part_id] <= RELABEL_MARGIN:
        return inst.part_id
    if BOLT_SIZES.index(best) < BOLT_SIZES.index(inst.part_id):
        if m[2] > BOLT_MAX_LENGTH[best]:
            return inst.part_id
        ys, xs = np.nonzero(inst.mask)
        h, w = inst.mask.shape
        if xs.min() <= 1 or ys.min() <= 1 or xs.max() >= w - 2 or ys.max() >= h - 2:
            return inst.part_id
    return best


class Perception:
    def __init__(self, part_weights: str, seat_weights: str | None, device: str | None = None):
        from ultralytics import YOLO
        self.parts = YOLO(part_weights)
        self.seats = YOLO(seat_weights) if seat_weights else None
        self.device = device
        self.size_check = os.environ.get("RC_SIZE_CHECK", "1") != "0"
        self.size_model = load_size_model(part_weights)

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

    size_check = True   # RC_SIZE_CHECK=0 turns the metric relabel off (set in __init__)

    def checked(self, insts: list[Instance], cam: Camera) -> list[Instance]:
        if not self.size_check:
            return insts
        for inst in insts:
            new = checked_size(inst, cam, self.size_model)
            if new != inst.part_id:
                inst.relabelled_from = inst.part_id
                inst.part_id = new
        return insts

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
        est.mask = inst.mask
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
            for inst in sorted((i for i in self.checked(self.detect_parts(views[cam_name], cam_name), cams[cam_name])
                                if i.part_id == part_id), key=lambda i: -i.conf):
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
            insts = [i for i in self.checked(self.detect_parts(views[cam_name], cam_name), cams[cam_name])
                     if i.part_id == part_id]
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


    # ------------------------------------------------------------------ classical fallback (no network)
    def classical_parts(self, views, cams, fixture=None, order=("right",), deadline: float | None = None) -> list:
        """Every kit part the classical detector sees (fallback_detect: bright metal blobs, size class from a
        metric silhouette fit with the calibrated camera), as PartEstimates like find_all's. Each carries the
        world pose of the fitted model: xy at the part's true height, and for bolts pose, head_xyz, tip_xyz. Right camera
        only by default: that is the view it was measured on (290 of 290 labelled bolts, right size)."""
        from . import fallback_detect as fd
        out = []
        for cam_name in order:
            if cam_name not in views or cam_name not in cams:
                continue
            cam = cams[cam_name]
            bgr = np.ascontiguousarray(views[cam_name][..., ::-1])   # the policy holds RGB frames
            for p in fd.find_parts(bgr, cam, fixture, kit_only=True, deadline=deadline):
                est = self._classical_estimate(p, cam_name, cam)
                if est is not None:
                    out.append(est)
        return out

    def nut_on_edge(self, img: np.ndarray, cam: Camera, near_xy, fixture=None, within: float = 0.05):
        """A nut standing on its edge near `near_xy`, seen by the classical silhouette fit in one view (the
        exact wrist camera from above): (world xy of its middle, unit xy of its hole axis), else None.

        The network never says a nut is on edge, so before this the policy grasped such nuts as if flat and
        set them in their pocket on edge (bolt_and_nut_to_fixture: 12 of seeds 900-939, every one failed)."""
        from . import fallback_detect as fd
        bgr = np.ascontiguousarray(img[..., ::-1])   # the policy holds RGB frames
        nuts = [p for p in fd.find_parts(bgr, cam, fixture, kit_only=True)
                if p.kind == "nut" and p.xy is not None and np.linalg.norm(np.asarray(p.xy) - near_xy) <= within]
        if not nuts:
            return None
        p = min(nuts, key=lambda p: np.linalg.norm(np.asarray(p.xy) - near_xy))
        if p.pose != "on_edge":
            return None
        # The silhouette from above is the nut's side: long across the hole axis, short along it.
        height = 0.5 * CELL["parts"][p.part_id]["across_flats"]
        w = [cam.to_plane(uv, height) for uv in np.asarray(p.contour, float)]
        w = np.array([x[:2] for x in w if x is not None])
        if len(w) < 8:
            return None
        _, _, vt = np.linalg.svd(w - w.mean(0), full_matrices=False)
        long = vt[0] / np.linalg.norm(vt[0])
        return np.asarray(p.xy, float), np.array([-long[1], long[0]])

    # ------------------------------------------------------------------ pose fix (P1): silhouette fit for every bolt
    def silhouette_fits(self, views, cams, fixture=None, order=("wrist", "right")) -> tuple[list, list]:
        """Every bolt the classical silhouette fit sees whole and with confidence, as (camera name, camera,
        fallback_detect.Part), and a note for every view that could not be fitted."""
        from . import fallback_detect as fd
        fits, notes = [], []
        for cam_name in order:
            if cam_name not in views or cam_name not in cams:
                continue
            bgr = np.ascontiguousarray(views[cam_name][..., ::-1])   # the policy holds RGB frames
            try:
                parts = fd.find_parts(bgr, cams[cam_name], fixture, kit_only=True)
            except Exception as exc:   # the fit is an improvement, never a reason to lose the goal
                notes.append(f"silhouette fit failed in the {cam_name} view ({type(exc).__name__}: {exc})")
                continue
            fits.extend((cam_name, cams[cam_name], p) for p in parts
                        if p.kind == "bolt" and p.head_xyz is not None and p.tip_xyz is not None
                        and not p.truncated and p.conf >= SILHOUETTE_POSE_MIN_CONF)
        return fits, notes

    @staticmethod
    def _fit_gap_px(est: "PartEstimate", p) -> float:
        """Pixels between the fitted bolt's middle, seen through the estimate's own camera, and its mask."""
        if est.mask is None or est.camera is None:
            return float("inf")
        uv = np.asarray(est.camera.project(0.5 * (np.asarray(p.head_xyz, float) + np.asarray(p.tip_xyz, float))), float)
        ys, xs = np.nonzero(est.mask)
        if len(xs) == 0 or not np.all(np.isfinite(uv)):
            return float("inf")
        return float(np.sqrt(((xs - uv[0]) ** 2 + (ys - uv[1]) ** 2).min()))

    def silhouette_pose(self, est: "PartEstimate", fits: list, fixture=None) -> tuple["PartEstimate", str | None]:
        """`est` (a bolt) with resting pose, head and tip taken from the silhouette fit of the same physical
        bolt, and the note that says so; (est, None) unchanged when no confident fit matches it.

        Same bolt: the fitted model's middle, projected into the estimate's own view, falls on its mask. The
        wrist view (exact camera) is preferred when its fit is confident, else the right view. A confident
        standing or leaning fit in either view is never replaced by a lying one. The part id stays the
        network's: when the fit measured another size, only its pose label and its head and tip pixels are
        used and the 3D points are rebuilt with this part's drawing."""
        import copy
        from . import bolt_strategies as bs
        if est.part_id not in bs.DRAWINGS or est.pose_source == "silhouette" or est.detector == "classical":
            return est, None
        matched = {}
        for cam_name, cam, p in fits:
            gap = self._fit_gap_px(est, p)
            limit = SILHOUETTE_SAME_VIEW_PX if cam_name == est.source else SILHOUETTE_OTHER_VIEW_PX
            if gap <= limit and (cam_name not in matched or gap < matched[cam_name][0]):
                matched[cam_name] = (gap, cam, p)
        if not matched:
            return est, None
        wrist, right = matched.get("wrist"), matched.get("right")
        name = "wrist" if wrist is not None and (right is None or wrist[2].conf >= SILHOUETTE_WRIST_MIN_CONF) else "right"
        other = right if name == "wrist" else wrist
        _, cam, p = matched[name]
        upright = (bs.STANDING, bs.LEANING)
        if (p.pose == bs.LYING and other is not None and other[2].pose in upright
                and other[2].conf >= SILHOUETTE_WRIST_MIN_CONF and bs.LYING not in other[2].alternatives):
            name, (_, cam, p) = ("right" if name == "wrist" else "wrist"), other   # never downgrade to lying
        head_px, tip_px = np.asarray(p.head_px, float), np.asarray(p.tip_px, float)
        if p.part_id == est.part_id:
            head, tip = np.asarray(p.head_xyz, float), np.asarray(p.tip_xyz, float)
        else:
            try:
                head, tip = self._rebuild_pose(cam, head_px, tip_px, bs.DRAWINGS[est.part_id], p.pose)
            except ValueError:
                return est, None
        out = copy.copy(est)
        out.pose, out.alternatives, out.pose_source = p.pose, tuple(p.alternatives), "silhouette"
        out.head_xyz, out.tip_xyz, out.head_px, out.tip_px = head, tip, head_px, tip_px
        out.camera, out.seen_from = cam, np.asarray(cam.pos[:2], float)
        level = (head - tip)[:2]
        if np.linalg.norm(level) > 0.005:      # a standing bolt has no direction on the table
            out.axis_xy, out.head_known = level / np.linalg.norm(level), True
        if p.pose in upright:                  # the network cast its mask onto the lying height: wrong for these
            out.xy = np.asarray(p.xy, float) if p.part_id == est.part_id else 0.5 * (head + tip)[:2]
        sized = "" if p.part_id == est.part_id else f", fit measured {p.part_id}, drawing of {est.part_id} used"
        return out, f"bolt pose from silhouette fit: {p.pose} ({name} view, conf {p.conf:.2f}{sized})"

    @staticmethod
    def _rebuild_pose(cam, head_px, tip_px, drawing, pose: str) -> tuple[np.ndarray, np.ndarray]:
        """World head and tip of a bolt of `drawing` in resting pose `pose` from its two pixels."""
        from . import bolt_strategies as bs
        if pose == bs.STANDING:
            head, tip = bs._cut(cam, head_px, tip_px, drawing, 0.0, 0.0)
            xy = 0.5 * (np.asarray(head)[:2] + np.asarray(tip)[:2])
            return np.r_[xy, head[2]], np.r_[xy, tip[2]]
        if pose == bs.LEANING:
            lean = bs.solve_lean(cam, head_px, tip_px, drawing, 0.0)
            if lean is None or lean[1] > bs.LEAN_FIT:
                raise ValueError("no lean of this drawing fits the pixels")
            head, tip = bs._cut(cam, head_px, tip_px, drawing, lean[0], 0.0)
            return np.asarray(head, float), np.asarray(tip, float)
        head_z, tip_z = drawing.lying_heights
        return np.asarray(bs.cut(cam, head_px, head_z), float), np.asarray(bs.cut(cam, tip_px, tip_z), float)

    # ------------------------------------------------------------------ P3: parts already seated on the fixture
    def seated_on(self, est: "PartEstimate", img: np.ndarray, cam: Camera, fixture) -> str | None:
        """P3. The seat (bore or hex pocket) a network detection already sits on, else None. Both must hold:
        at least half of its pixels lie inside the cyan block's outline (the classical detector's own rule
        for "a part already seated on the block"), and its middle, cast onto the block's top, is at a seat
        mouth. A part on the table, or a bolt leaning on the block's side, passes neither test."""
        import cv2
        from . import fallback_detect as fd
        if fixture is None or est.mask is None:
            return None
        ys, xs = np.nonzero(est.mask)
        if len(xs) == 0:
            return None
        hsv = cv2.cvtColor(np.ascontiguousarray(img[..., ::-1]), cv2.COLOR_BGR2HSV)
        outline = fd.fixture_outline(hsv, cam, fixture)
        if outline is None or not np.all(np.isfinite(outline)):
            return None
        block = np.zeros(est.mask.shape, np.uint8)
        cv2.fillConvexPoly(block, np.round(outline).astype(np.int32), 1)
        if float((block[ys, xs] > 0).mean()) < fd.ON_FIXTURE_FRACTION:
            return None
        middle = np.array([xs.mean(), ys.mean()])
        for name in CELL["seats_nominal_world"]:
            if not name.startswith(("bore_", "hex_")):
                continue
            seat = fixture_to_world(keypoint_local3(name), *fixture)
            at_top = cam.to_plane(middle, float(seat[2]) + SEATED_ABOVE_TOP)
            if at_top is not None and np.linalg.norm(at_top[:2] - seat[:2]) <= SEATED_NEAR_SEAT:
                return name
        return None

    def _classical_estimate(self, p, cam_name: str, cam: Camera):
        ys, xs = np.nonzero(p.mask)
        if p.conf < CLASSICAL_MIN_CONF or len(xs) < 8:
            return None
        pts = np.stack([xs, ys], 1).astype(float)
        _, _, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
        centre = np.asarray(p.centre_px, float)
        if p.head_px is not None:   # bolts: xy is used as the centre of mass (fixture.bolt_pinch): cast that pixel
            d = CELL["parts"][p.part_id]
            along = (d["com"][0] - d["tip_x"]) / (d["head_local_x"] - d["tip_x"])
            centre = np.asarray(p.tip_px, float) + along * (np.asarray(p.head_px, float) - np.asarray(p.tip_px, float))
        inst = Instance(cam_name, p.part_id, float(p.conf), p.mask, centre, vt[0],
                        float(np.ptp(pts @ vt[0])), int(len(xs)))
        loc = self.locate(inst, cam)
        if loc is None:
            return None
        est = self.orient(inst, cam, PartEstimate(p.part_id, loc[0], loc[1], cam_name, float(p.conf)))
        est.detector = "classical"
        est.truncated = bool(p.truncated)
        if p.xy is not None:        # the fitted pose's centre at its true height, not a blob pixel cast on the table
            est.xy = np.asarray(p.xy, float)
        if p.head_px is not None:   # bolts: pixels, resting pose and 3D head and tip all from the fitted model
            est.head_px, est.tip_px = np.asarray(p.head_px, float), np.asarray(p.tip_px, float)
            est.camera, est.seen_from = cam, np.asarray(cam.pos[:2], float)
            est.pose, est.alternatives = p.pose, tuple(p.alternatives)
            est.head_xyz, est.tip_xyz = np.asarray(p.head_xyz, float), np.asarray(p.tip_xyz, float)
            level = (est.head_xyz - est.tip_xyz)[:2]
            est.head_known = bool(np.linalg.norm(level) > 0.005)   # a standing bolt has no direction on the table
            if est.head_known:
                est.axis_xy = level / np.linalg.norm(level)
        return est

    def classical_merge(self, ests: list, classical: list, pids, resize: bool, add: bool,
                        whole_only: bool = False) -> tuple[list, list]:
        """One candidate set from network and classical estimates, and a note for every change made.

        Estimates of the same shape within 3 cm are one physical part. The network's estimate stays unless
        `resize` is set and the classical one, seen whole and with confidence, measures another size and no
        classical part there agrees with the network: then the classical estimate (its size and its own
        pixels) takes its place, or the part is dropped when that size is not wanted. With `add`, wanted
        classical parts the network did not see join the set; `whole_only` leaves out parts cut by the image
        border (a cut part reads small, which a size comparison must not trust)."""
        shape = pids[0].split("_")[0]
        classical = [c for c in classical if c.part_id.split("_")[0] == shape]
        out, notes = [], []
        for e in ests:
            near = [c for c in classical if np.linalg.norm(c.xy - e.xy) <= CLASSICAL_SAME_PART]
            sure = [c for c in near if c.conf >= CLASSICAL_VETO_CONF and not c.truncated]
            if not resize or not sure or any(c.part_id == e.part_id for c in near):
                out.append(e)
                continue
            c = max(sure, key=lambda x: x.conf)
            if c.part_id in pids:
                out.append(c)
                notes.append(f"classical detector resized {e.part_id} to {c.part_id}")
            else:
                notes.append(f"classical detector rejected {e.part_id} (it measures {c.part_id})")
        if add:
            for c in classical:
                if c.part_id not in pids or (whole_only and c.truncated):
                    continue
                if all(np.linalg.norm(c.xy - o.xy) > CLASSICAL_SAME_PART for o in out + ests):
                    out.append(c)
                    notes.append(f"classical detector supplied {c.part_id}")
        return out, notes

    def calibrate_sides(self, keypoints: dict, fixture, cams: dict[str, Camera], min_conf: float = 0.5,
                        max_reproj_px: float = float("inf")) -> dict[str, Camera]:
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
            if ok.sum() < 3:
                continue
            res = calibrate_camera(P[ok], kp[ok, :2], cams[name])
            if res is not None and res[1] <= max_reproj_px:
                out[name] = res[0]
        return out


def nominal_cameras(wrist: Camera) -> dict[str, Camera]:
    return {"wrist": wrist, "left": side_camera("left"), "right": side_camera("right")}
