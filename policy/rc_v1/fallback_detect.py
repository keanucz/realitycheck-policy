"""Classical (no neural network) fallback part detector: numpy + OpenCV only.

    parts = find_parts(image_bgr, camera=None, fixture=None)

How it works
  1. Segment "bright, unsaturated" pixels (metal parts) with hysteresis: strong seeds grow into weaker
     neighbours. The table is dark brown, the fixture saturated cyan, shadows dark, so none of them pass.
  2. Keep connected blobs whose centre lies inside the workspace rectangle on the table plane (this drops
     the room, the robot base and the wall) and that are not printed text on the fixture.
  3. For each blob, render the silhouette of every catalogue part in every resting pose (bolt lying,
     leaning head-down, standing on its head; nut flat; washer flat) at the blob's place with the real
     camera, and keep the hypothesis whose silhouette overlaps the blob best (IoU). The size class comes
     from metric geometry, not from what a network has seen.

`camera` is any object with `.project(xyz) -> uv`, `.ray(uv)`, `.to_plane(uv, z)` and `.pos`
(policy/rc_v1/geometry.Camera fits). With camera=None the nominal RIGHT side camera is used, so the
default only makes sense for right-camera frames. Images are BGR (cv2.imread); the policy holds RGB frames,
so convert with image[..., ::-1] (see INTEGRATION.md).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

# ------------------------------------------------------------------ catalogue (metres, from cell.json)
BOLTS = {  # size: (part_id, shank diameter, length under head, head height, across flats)
    "m16": ("bolt_m16x50", 0.016, 0.050, 0.0100, 0.024),
    "m24": ("bolt_m24x70", 0.024, 0.070, 0.0150, 0.036),
    "m30": ("bolt_m30x100", 0.030, 0.100, 0.0187, 0.046),
}
NUTS = {  # size: (part_id, across flats, thickness); m12..m20 are decoys, not kit parts
    "m24": ("nut_m24", 0.036, 0.0215), "m30": ("nut_m30", 0.046, 0.0256), "m36": ("nut_m36", 0.055, 0.0310),
    "m12": ("nut_m12", 0.018, 0.0108), "m16": ("nut_m16", 0.024, 0.0148), "m20": ("nut_m20", 0.030, 0.0180),
}
WASHERS = {  # size: (part_id, outer diameter, thickness); only m33 is a kit part
    "m33": ("washer_m33", 0.060, 0.0050), "m12": ("washer_m12", 0.024, 0.0025),
    "m16": ("washer_m16", 0.030, 0.0030), "m20": ("washer_m20", 0.037, 0.0030),
}
KIT = {"bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m24", "nut_m30", "nut_m36", "washer_m33"}

# ------------------------------------------------------------------ tunables (chosen on overlays + the 160 scenes)
SEED_V = 165                      # a blob needs a few pixels at least this bright
GROW_V, GROW_S = 100, 28          # blob core: at least this bright, at most this saturated
BRIGHT_S_RATIO = 0.62             # ... and at most this share of the table's median saturation
DARK_V, DARK_S = 45, 30           # unlit metal faces next to a core: any brightness above black, greyish
COLD_MARGIN, COLD_RATIO = 6.0, 0.4   # ... and colder (R - B) than the table by this margin / to this share
DARK_REACH_PX = 12                # how far a core may spread into such pixels
MIN_SEED_PX = 3
AREA_PX = (18, 9000)              # plausible blob area
WORKSPACE = ((0.30, 1.02), (-0.82, 0.68))   # table-plane rectangle (x range, y range) parts can be in
FIXTURE_HUE, FIXTURE_S, FIXTURE_V = (80, 108), 90, 110
ON_FIXTURE_FRACTION = 0.5         # blobs with this share of pixels inside the fixture outline are dropped
LEAN_ELEVATIONS = (40.0, 50.0, 60.0, 70.0)  # degrees; the practice scenes lean at 45 to 60
LEAN_PENALTY = 0.04               # a leaning hypothesis must beat lying/standing by this much IoU
LEAN_NEAR_FIXTURE_PX = 14         # and the blob must touch the fixture (bolts lean on the block)
HOLE_MIN_WASHER = 0.10            # hole area / filled area: a washer shows its hole
HOLE_MAX_BOLT = 0.12              # a bolt has no hole (thread shading makes small ones)
TRUNCATED_CONF = 0.7              # confidence factor for a blob cut by the image border
MIN_IOU = 0.45                    # below this nothing in the catalogue explains the blob
FIXTURE_HALF, FIXTURE_TOP = (0.125, 0.115), 0.115
NOMINAL_RIGHT = {"pos": (1.1212, -0.1976, 0.5601), "fovy": 54.9,
                 "xyaxes": (0.43279, 0.90074, -0.03695, -0.59615, 0.3167, 0.73777)}


class SimpleCamera:
    """Pinhole camera, MuJoCo convention (looks down -z, x right, y up). Same maths as rc_v1 geometry.Camera."""

    def __init__(self, pos, rot, fovy: float, width: int = 640, height: int = 360):
        self.pos = np.asarray(pos, float)
        self.rot = np.asarray(rot, float).reshape(3, 3)   # columns: camera x, y, z axes in world
        self.f = (height / 2) / math.tan(math.radians(fovy) / 2)
        self.w, self.h = width, height

    def project(self, p) -> np.ndarray:
        rel = (np.asarray(p, float) - self.pos) @ self.rot
        z = -rel[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (self.w - 1) / 2 + self.f * rel[..., 0] / z
            v = (self.h - 1) / 2 - self.f * rel[..., 1] / z
        return np.stack([u, v], -1)

    def ray(self, uv) -> np.ndarray:
        d = self.rot @ np.array([(uv[0] - (self.w - 1) / 2) / self.f, ((self.h - 1) / 2 - uv[1]) / self.f, -1.0])
        return d / np.linalg.norm(d)

    def to_plane(self, uv, z: float):
        d = self.ray(uv)
        if d[2] > -1e-6:
            return None
        return self.pos + d * ((z - self.pos[2]) / d[2])


def nominal_right_camera() -> SimpleCamera:
    x = np.asarray(NOMINAL_RIGHT["xyaxes"][:3], float)
    x /= np.linalg.norm(x)
    y = np.asarray(NOMINAL_RIGHT["xyaxes"][3:], float)
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    return SimpleCamera(NOMINAL_RIGHT["pos"], np.column_stack([x, y, np.cross(x, y)]), NOMINAL_RIGHT["fovy"])


@dataclass
class Part:
    kind: str                         # "bolt" | "nut" | "washer"
    size: str                         # "m16" | "m24" | "m30" | "m36" | "m33" | decoy sizes
    part_id: str                      # catalogue id, e.g. "bolt_m24x70"
    conf: float                       # 0..1: silhouette overlap, lowered when another size fits nearly as well
    centre_px: np.ndarray             # pixel of the fitted part's middle (the blob centroid unless cut off)
    mask: np.ndarray                  # bool HxW, the blob with its holes filled
    contour: np.ndarray               # (N, 2) outline pixels
    head_px: np.ndarray | None = None  # bolts: head centre pixel (the engine's bolt keypoint)
    tip_px: np.ndarray | None = None   # bolts: shank end pixel
    pose: str | None = None           # bolts: "lying" | "leaning" | "standing"; nuts and washers: "flat" | "on_edge"
    xy: np.ndarray | None = None      # world xy of the part's middle
    iou: float = 0.0
    in_kit: bool = True               # False for decoys (small nuts and washers)
    scores: dict = field(default_factory=dict)   # best IoU per (kind, size), for debugging
    truncated: bool = False           # cut by the image border (confidence is lowered)


# ------------------------------------------------------------------ segmentation
def workspace_polygon(camera) -> np.ndarray:
    (x0, x1), (y0, y1) = WORKSPACE
    corners = np.array([(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)])
    return camera.project(corners)


def fixture_outline(hsv: np.ndarray, camera=None, fixture=None) -> np.ndarray | None:
    """Convex outline (N, 2) of the cyan fixture: from its colour, or from its pose when that is given."""
    if camera is not None and fixture is not None:
        hx, hy = FIXTURE_HALF
        x, y, yaw = fixture
        c, s = math.cos(yaw), math.sin(yaw)
        pts = [(x + c * a - s * b, y + s * a + c * b, z) for a in (-hx, hx) for b in (-hy, hy) for z in (0.0, FIXTURE_TOP)]
        return cv2.convexHull(camera.project(np.array(pts)).astype(np.float32)).reshape(-1, 2)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    cyan = ((h >= FIXTURE_HUE[0]) & (h <= FIXTURE_HUE[1]) & (s >= FIXTURE_S) & (v >= FIXTURE_V)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cyan)
    if n < 2 or stats[1:, cv2.CC_STAT_AREA].max() < 400:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(lab == big)
    return cv2.convexHull(np.stack([xs, ys], 1).astype(np.float32)).reshape(-1, 2)


def table_tone(image_bgr: np.ndarray, hsv: np.ndarray, work_mask: np.ndarray) -> tuple[float, float, float]:
    """Median saturation, brightness and warmth (R - B) of the workspace (mostly bare table), per scene."""
    inside = work_mask > 0
    if int(inside.sum()) < 100:
        return 45.0, 80.0, 12.0
    warm = image_bgr[..., 2][inside].astype(np.int16) - image_bgr[..., 0][inside]
    return float(np.median(hsv[..., 1][inside])), float(np.median(hsv[..., 2][inside])), float(np.median(warm))


def metal_mask(image_bgr: np.ndarray, hsv: np.ndarray, work_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(int32 label image of metal blobs, uint8 mask of their bright cores). Thresholds follow the scene.

    Bright unsaturated pixels connected to a few very bright seeds make the core of a blob. The core then
    spreads a few pixels into darker neighbours that are colder than the table (a bolt head's unlit faces
    are bluish grey, the table is warm brown), so a half-lit bolt keeps its true outline."""
    s, v = hsv[..., 1], hsv[..., 2]
    table_s, table_v, table_warm = table_tone(image_bgr, hsv, work_mask)
    s_bright = float(np.clip(BRIGHT_S_RATIO * table_s, 14, GROW_S))
    bright = ((v >= max(GROW_V, table_v + 25)) & (s <= s_bright)).astype(np.uint8)
    seed = (v >= SEED_V) & (bright > 0)
    n, lab = cv2.connectedComponents(bright, connectivity=8)
    counts = np.bincount(lab[seed], minlength=n)
    keep = np.nonzero(counts >= MIN_SEED_PX)[0]
    core = np.isin(lab, keep[keep > 0]).astype(np.uint8)
    warm = image_bgr[..., 2].astype(np.int16) - image_bgr[..., 0]
    cold = warm <= min(table_warm - COLD_MARGIN, COLD_RATIO * table_warm)
    allowed = (core > 0) | (cold & (s <= DARK_S) & (v >= DARK_V))
    kernel = np.ones((3, 3), np.uint8)
    grown = core
    for _ in range(DARK_REACH_PX):
        grown = ((cv2.dilate(grown, kernel) > 0) & allowed).astype(np.uint8)
    grown = cv2.morphologyEx(grown, cv2.MORPH_OPEN, kernel) | core      # thin leaks into the table go
    grown = cv2.morphologyEx(grown, cv2.MORPH_CLOSE, kernel)
    return cv2.connectedComponents(grown, connectivity=8)[1].astype(np.int32), core


@dataclass
class Blob:
    mask: np.ndarray        # bool HxW, holes filled
    contour: np.ndarray     # (N, 2) float
    centre: np.ndarray      # centroid of the filled mask
    axis: np.ndarray        # unit long axis in the image
    hole: float             # hole area / filled area
    box: tuple              # x0, y0, x1, y1 padded region of interest
    near_fixture: bool
    truncated: bool = False  # cut by the image border: its centroid is not the part's middle
    ring: float = 0.0        # hole share of the bright core alone (thread grooves count, so only washers use it)


def _close_at_border(raw: np.ndarray) -> tuple[np.ndarray, bool]:
    """A ring cut by the image edge is a "C": join its two ends along the edge so its hole still counts."""
    closed, truncated = raw.copy(), False
    for line in (closed[0], closed[-1], closed[:, 0], closed[:, -1]):   # views: writing fills `closed`
        idx = np.nonzero(line)[0]
        if len(idx):
            truncated = True
            line[idx.min():idx.max() + 1] = 1
    return closed, truncated


def _hole_share(raw: np.ndarray) -> float:
    """Hole area / filled area of a mask (pieces filled one by one, ends joined along the image border)."""
    closed, _ = _close_at_border(raw)
    cs, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(raw)
    cv2.drawContours(filled, cs, -1, 1, -1)
    total = int(filled.sum())
    return 0.0 if total == 0 else 1.0 - float((raw & filled).sum()) / total


def _blob(lab: np.ndarray, label: int, core: np.ndarray, fix_mask: np.ndarray | None) -> Blob | None:
    raw = (lab == label).astype(np.uint8)
    closed, truncated = _close_at_border(raw)
    cs, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    filled = np.zeros_like(raw)
    cv2.drawContours(filled, [c], -1, 1, -1)
    area = int(filled.sum())
    if not AREA_PX[0] <= area <= AREA_PX[1]:
        return None
    ys, xs = np.nonzero(filled)
    pts = np.stack([xs, ys], 1).astype(float)
    centre = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - centre, full_matrices=False)
    near = False
    if fix_mask is not None:
        if (fix_mask[ys, xs] > 0).mean() >= ON_FIXTURE_FRACTION:
            return None                                   # printed text or a part already seated on the block
        k = 2 * LEAN_NEAR_FIXTURE_PX + 1
        near = bool((cv2.dilate(filled, np.ones((k, k), np.uint8)) & fix_mask).any())
    pad = 12 + int(0.6 * max(np.ptp(xs), np.ptp(ys)))
    h, w = raw.shape
    box = (max(0, xs.min() - pad), max(0, ys.min() - pad), min(w, xs.max() + pad + 1), min(h, ys.max() + pad + 1))
    hole = 1.0 - float((raw[ys, xs] > 0).sum()) / area
    ring = max(hole, _hole_share(raw & core))   # a ring's bright core keeps its hole even when the blob filled it
    return Blob(filled.astype(bool), c.reshape(-1, 2).astype(float), centre, vt[0], hole, box, near, truncated, ring)


def find_blobs(image_bgr: np.ndarray, camera, fixture=None) -> list[Blob]:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    work = workspace_polygon(camera).astype(np.float32)
    work_mask = np.zeros(hsv.shape[:2], np.uint8)
    cv2.fillConvexPoly(work_mask, np.round(work).astype(np.int32), 1)
    outline = fixture_outline(hsv, camera, fixture)
    fix_mask = None
    if outline is not None:
        fix_mask = np.zeros(hsv.shape[:2], np.uint8)
        cv2.fillConvexPoly(fix_mask, np.round(outline).astype(np.int32), 1)
        work_mask[fix_mask > 0] = 0
    lab, core = metal_mask(image_bgr, hsv, work_mask)
    blobs = []
    for label in np.unique(lab):
        if label == 0:
            continue
        b = _blob(lab, int(label), core, fix_mask)
        if b is not None and cv2.pointPolygonTest(work, (float(b.centre[0]), float(b.centre[1])), False) >= 0:
            blobs.append(b)
    return blobs


# ------------------------------------------------------------------ part models (convex solids as point sets)
def _ring(centre, axis, radius: float, n: int = 16) -> np.ndarray:
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.asarray(centre, float) + radius * (np.outer(np.cos(t), u) + np.outer(np.sin(t), w))


def bolt_model(size: str, axis) -> tuple[list, np.ndarray, np.ndarray]:
    """Solids, head centre and tip of a bolt whose tip->head direction is `axis`, resting on z = 0."""
    _, d, under, hh, af = BOLTS[size]
    a = np.asarray(axis, float)
    tip = np.zeros(3)
    r_head = 0.54 * af                                  # between half across-flats and half across-corners
    shank = np.vstack([_ring(tip, a, d / 2), _ring(tip + under * a, a, d / 2)])
    head = np.vstack([_ring(tip + under * a, a, r_head), _ring(tip + (under + hh) * a, a, r_head)])
    lift = np.array([0.0, 0.0, -min(shank[:, 2].min(), head[:, 2].min())])
    return [shank + lift, head + lift], tip + (under + 0.5 * hh) * a + lift, tip + lift


def disc_model(radius: float, thickness: float) -> list:
    up = np.array([0.0, 0.0, 1.0])
    return [np.vstack([_ring((0, 0, 0), up, radius, 20), _ring((0, 0, thickness), up, radius, 20)])]


def axis_candidates(camera, centre_px, axis_px, elevation: float) -> list[np.ndarray]:
    """Unit 3D directions at `elevation` (radians, signed) that the camera sees along the blob's image axis."""
    if abs(abs(elevation) - math.pi / 2) < 1e-6:
        return [np.array([0.0, 0.0, math.copysign(1.0, elevation)])]
    m = np.cross(camera.ray(centre_px - 20 * axis_px), camera.ray(centre_px + 20 * axis_px))
    m /= np.linalg.norm(m)
    c, s = math.cos(elevation), math.sin(elevation)
    amp = math.hypot(m[0], m[1]) * c
    if amp < 1e-9 or abs(m[2] * s / amp) > 1.0:
        return []
    phi, d = math.atan2(m[1], m[0]), math.acos(-m[2] * s / amp)
    return [np.array([c * math.cos(phi + k * d), c * math.sin(phi + k * d), s]) for k in (1, -1)]


# ------------------------------------------------------------------ silhouette matching
def _render(camera, solids, anchor, blob: Blob, keypoints=()):
    """Draw the solids so that their middle `anchor` sits on the blob centre; IoU with the blob, shifted keypoints."""
    target = camera.to_plane(blob.centre, float(anchor[2]))
    if target is None:
        return 0.0, []
    move = np.array([target[0] - anchor[0], target[1] - anchor[1], 0.0])
    x0, y0, x1, y1 = blob.box
    polys = [cv2.convexHull(camera.project(s + move).astype(np.float32)).reshape(-1, 2) for s in solids]
    if not all(np.isfinite(p).all() for p in polys):
        return 0.0, []
    canvas = np.zeros((y1 - y0, x1 - x0), np.uint8)
    shift = np.zeros(2)
    passes = 6 if blob.truncated else 2         # later passes slide the drawing onto the blob's centroid
    for attempt in range(passes):
        canvas[:] = 0
        for p in polys:
            cv2.fillConvexPoly(canvas, np.round((p + shift - (x0, y0)) * 8).astype(np.int32), 1, cv2.LINE_8, 3)
        mom = cv2.moments(canvas, binaryImage=True)
        if mom["m00"] < 1:
            return 0.0, []
        if attempt < passes - 1:
            shift = shift + blob.centre - (np.array([mom["m10"], mom["m01"]]) / mom["m00"] + (x0, y0))
    roi = blob.mask[y0:y1, x0:x1]
    inter = float((roi & (canvas > 0)).sum())
    union = float(roi.sum() + (canvas > 0).sum() - inter)
    pix = [camera.project(np.asarray(k) + move) + shift for k in (*keypoints, anchor)]
    return inter / max(union, 1.0), pix


def _bolt_hypotheses(camera, blob: Blob) -> list[dict]:
    out = []
    for size, (pid, d, under, hh, af) in BOLTS.items():
        tilt = math.atan2(0.5 * (af - d), under + 0.5 * hh)   # lying: head end a little higher than the tip
        poses = [("lying", tilt), ("standing", -math.pi / 2)]
        if blob.near_fixture:
            poses += [("leaning", -math.radians(e)) for e in LEAN_ELEVATIONS]
        for pose, elevation in poses:
            for axis in axis_candidates(camera, blob.centre, blob.axis, elevation):
                solids, head, tip = bolt_model(size, axis)
                mid = 0.5 * (head + tip)
                iou, pix = _render(camera, solids, mid, blob, (head, tip))
                if pix:
                    out.append({"kind": "bolt", "size": size, "part_id": pid, "pose": pose, "iou": iou,
                                "score": iou - (LEAN_PENALTY if pose == "leaning" else 0.0),
                                "head_px": pix[0], "tip_px": pix[1], "model_px": pix[2], "z": float(mid[2])})
    return out


def _round_hypotheses(camera, blob: Blob) -> list[dict]:
    """Nuts and washers lying flat, and nuts standing on one flat (hole axis level, six yaws tried)."""
    out = []
    for kind, table in (("nut", NUTS), ("washer", WASHERS)):
        for size, (pid, width, thick) in table.items():
            radius = 0.54 * width if kind == "nut" else 0.5 * width
            models = [("flat", disc_model(radius, thick), np.array([0.0, 0.0, 0.5 * thick]))]
            if kind == "nut":
                for yaw in np.radians(np.arange(0.0, 180.0, 30.0)):
                    a = np.array([math.cos(yaw), math.sin(yaw), 0.0])
                    centre = np.array([0.0, 0.0, radius])
                    solid = np.vstack([_ring(centre - 0.5 * thick * a, a, radius), _ring(centre + 0.5 * thick * a, a, radius)])
                    models.append(("on_edge", [solid], centre))
            for pose, solids, anchor in models:
                iou, pix = _render(camera, solids, anchor, blob)
                if pix:
                    out.append({"kind": kind, "size": size, "part_id": pid, "pose": pose, "iou": iou, "score": iou,
                                "model_px": pix[0], "z": float(anchor[2])})
    return out


def classify(camera, blob: Blob) -> Part | None:
    hyps = []
    if blob.hole <= HOLE_MAX_BOLT:
        hyps += _bolt_hypotheses(camera, blob)
    hyps += [h for h in _round_hypotheses(camera, blob) if h["kind"] == "nut" or blob.ring >= HOLE_MIN_WASHER]
    if not hyps:
        return None
    best = max(hyps, key=lambda h: h["score"])
    if best["iou"] < MIN_IOU:
        return None
    per_class: dict = {}
    for h in hyps:
        key = (h["kind"], h["size"])
        per_class[key] = max(per_class.get(key, 0.0), h["score"])
    rival = max((v for k, v in per_class.items() if k != (best["kind"], best["size"])), default=0.0)
    conf = float(np.clip(best["iou"], 0, 1) * np.clip(0.5 + 5.0 * (best["score"] - rival), 0.5, 1.0))
    if blob.truncated:
        conf *= TRUNCATED_CONF
    world = camera.to_plane(best["model_px"], best["z"])
    return Part(best["kind"], best["size"], best["part_id"], conf, np.asarray(best["model_px"], float), blob.mask,
                blob.contour, best.get("head_px"), best.get("tip_px"), best["pose"],
                None if world is None else world[:2], best["iou"], best["part_id"] in KIT,
                {f"{k[0]}_{k[1]}": round(v, 3) for k, v in per_class.items()}, blob.truncated)


def find_parts(image_bgr: np.ndarray, camera=None, fixture=None, kit_only: bool = False) -> list[Part]:
    """Every part the classical detector sees in a BGR frame, most confident first.

    camera   object with project / ray / to_plane / pos (the calibrated side camera); None = nominal right camera
    fixture  (x, y, yaw) of the cyan block when known; None = found by colour
    kit_only drop decoys (small nuts and washers that no task asks for)
    """
    camera = camera if camera is not None else nominal_right_camera()
    image_bgr = np.ascontiguousarray(image_bgr)
    parts = []
    for blob in find_blobs(image_bgr, camera, fixture):
        part = classify(camera, blob)
        if part is not None and (part.in_kit or not kit_only):
            parts.append(part)
    return sorted(parts, key=lambda p: -p.conf)


def draw(image_bgr: np.ndarray, parts: list[Part], scale: int = 2) -> np.ndarray:
    """Debug overlay: outlines, labels, head (red) and tip (blue) dots."""
    vis = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for p in parts:
        colour = (0, 255, 0) if p.in_kit else (160, 160, 160)
        cv2.polylines(vis, [np.round(p.contour * scale).astype(np.int32)], True, colour, 1)
        u, v = np.round(p.centre_px * scale).astype(int)
        cv2.putText(vis, f"{p.kind[0]}{p.size[1:]} {p.pose or ''} {p.conf:.2f}", (u + 8, v - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        if p.head_px is not None:
            cv2.circle(vis, tuple(np.round(p.head_px * scale).astype(int)), 3, (0, 0, 255), -1)
            cv2.circle(vis, tuple(np.round(p.tip_px * scale).astype(int)), 3, (255, 0, 0), -1)
    return vis
