"""Read the task's goals from the goal images, without the instruction.

Every request carries three `goal` pictures: the finished scene from the same cameras, with the same
fixture pose, lighting and parked arm as the current pictures. So the two sets are pixel aligned and
their difference is the task:

  * a part that is on the table NOW and gone in the GOAL picture is a part that must be moved
    (found with the classical detector on the current picture: kind, size, pixels);
  * the place where metal APPEARS in the goal picture is its destination. The fixture pose gives every
    seat's position, so each seat is tested as a hypothesis ("did a bolt head appear over bore_m24?",
    "did a washer rim appear around it?", "did metal appear in the tray?") instead of needing a
    free-standing detection of a half hidden part.

numpy + cv2 only. Images are BGR (the policy holds RGB frames: flip them before calling).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

try:  # inside the policy package
    from . import fallback_detect as fd
except ImportError:  # standalone: a fallback_detect already on the path, else the one next to this folder
    try:
        import fallback_detect as fd
    except ImportError:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fallback_detect"))
        import fallback_detect as fd

VIEW_ORDER = ("wrist", "right", "left")   # the wrist camera's pose is exact and it looks down on the fixture
DIFF_THRESHOLD = 26          # 0..255 per channel after a light blur: JPEG noise stays below, a part does not
METAL_MAX_S, METAL_MIN_V = 80, 105   # the printed grey parts: little colour, brighter than the dark table
MOVED_SHARE = 0.5            # share of a detected part's pixels that changed: it is gone in the goal picture
SEAT_SHARE = 0.5             # share of a seat's test region where metal appeared: the seat is filled
WEAK_SHARE = 0.2             # below this a seat shows no sign of a part at all
RIM_ALONE_SHARE = 0.8        # a washer rim with no washer seen leaving the table needs this much (a big bolt head nears the ring)
TRAY_MIN_PX = 60             # appeared metal pixels inside the tray outline (a lying M16 bolt is about 250)
RING_REACH_PX = 14           # an appeared blob this close to an unmoved bolt sits on that bolt
SAME_PART_M = 0.07           # two views' detections of one kind this close are one physical part
STAND_MARGIN = 0.15          # a standing bolt in the tray must explain this much more than a lying one

# Fixture drawing (cell.json): seat positions at the nominal fixture pose, metres.
FIXTURE_NOMINAL = (0.594, 0.009, -math.pi / 2)
BLOCK_TOP_Z = 0.115
BORES = {"bore_m16": (0.5975, 0.0018), "bore_m24": (0.68, 0.0018), "bore_m30": (0.5115, 0.0018)}
POCKETS = {"hex_m24": (0.5115, -0.06835), "hex_m30": (0.6715, -0.06835), "hex_m36": (0.589, -0.06835)}
TRAY_XY, TRAY_HALF, TRAY_FLOOR_Z = (0.594, 0.0825), (0.111, 0.0475), 0.004   # half extents along nominal x (its long side), y
BLOCK_X, BLOCK_Y, TRAY_Y, TRAY_TOP_Z = (0.479, 0.709), (-0.116, 0.035), (0.035, 0.134), 0.022   # outline at the nominal pose
REGISTER_MIN_PX = 800        # cyan pixels a view needs before the fixture pose is registered to it
REGISTER_GAIN = 0.02         # overlap a registered pose must win before it replaces the given one
VIEW_TRUST = {"wrist": 1.0, "right": 0.9, "left": 0.5}   # the classical detector's label, by camera (measured audit)
RAYS_MEET_M = 0.05           # two views' rays to a blob pass this close: one physical part
LONG_ASPECT, ROUND_ASPECT = 1.6, 1.4   # a part lying in the tray: a bolt is this much longer than wide, a nut or washer is not
BOLT_LENGTH_CUTS = (0.072, 0.102)      # overall length between M16 (60 mm), M24 (85 mm) and M30 (119 mm)
ROUND_WIDTH_CUTS = (0.044, 0.054)      # mean width between the M24 (39 mm), M30 (50 mm) nuts and the M36 nut or washer (60 mm)
WASHER_OUTER_R, WASHER_T = 0.030, 0.005
HEAD_TEST_R = 0.008          # a disc this wide at a bore's centre: dark hole now, bolt head in the goal
RIM_OUTER_R = 0.0285         # washer rim test ring: from just outside the bolt head's corners to here


@dataclass(frozen=True)
class Goal:
    """One part that must move, and where it ends up."""
    kind: str                           # "bolt" | "nut" | "washer"
    size: str                           # "m24"
    part_id: str                        # "bolt_m24x70"
    seat_class: str                     # tray | tray_standing | bore | pocket | washer_over_bore |
    #                                     bolt_through_washer | washer_on_bolt
    seat: str                           # "tray" | "bore_m24" | "hex_m30" | "" (on another part)
    pose: str                           # resting pose: lying | standing | head_up | flat
    on: str = ""                        # part id of the part it rests on (washer under a bolt, bolt under a washer)
    now_xy: tuple | None = None         # world xy of the part NOW (None: its start was not seen)
    now_px: Mapping[str, tuple] = field(default_factory=dict)   # view -> centre pixel NOW
    dest_xyz: tuple | None = None       # world position of the part's centre in the goal scene
    confidence: float = 0.0
    seen_size: str = ""                 # the detector's size when the seat implied another one
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def key(self) -> tuple:
        """(part id, seat, pose, on): the engine's goal grammar, for comparing with a task file."""
        return (self.part_id, self.seat, "standing" if self.seat_class == "tray_standing" else "", self.on)

    def as_parser_goal(self, ordered: bool = False) -> dict:
        """The same dict instructions.parse_goals emits, with every size the pictures give made explicit."""
        mm = int(self.size[1:])
        seat = {"bore": "hole", "washer_over_bore": "hole", "bolt_through_washer": "hole", "pocket": "pocket",
                "tray": "tray", "tray_standing": "tray", "washer_on_bolt": None}[self.seat_class]
        on = {"bolt_through_washer": "washer", "washer_on_bolt": "bolt"}.get(self.seat_class)
        on_mm = int(self.on.split("_m")[1].split("x")[0]) if (self.on and on == "bolt") else None
        return {"shape": self.kind, "size": None, "near": None, "seat": seat, "size_mm": mm,
                "seat_mm": int(self.seat.split("_m")[1]) if "_m" in self.seat else None,
                "pose": "standing" if self.seat_class == "tray_standing" else None,
                "on": on, "on_mm": on_mm, "ordered": ordered}


@dataclass(frozen=True)
class Source:
    """A part seen in the current pictures."""
    kind: str
    size: str
    part_id: str
    conf: float
    xy: tuple | None
    pose: str | None
    px: Mapping[str, tuple]
    masks: Mapping[str, np.ndarray]
    moved: float                        # largest share of its pixels that changed, over the views that see it


# ------------------------------------------------------------------ fixture geometry
def _rot(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def seat_world(nominal_xy: Sequence[float], fixture: Sequence[float]) -> np.ndarray:
    """World xy of a point drawn at the nominal fixture pose, for the fixture pose (x, y, yaw) of this episode."""
    nx, ny, nyaw = FIXTURE_NOMINAL
    local = _rot(-nyaw) @ (np.asarray(nominal_xy, float) - [nx, ny])
    return _rot(fixture[2]) @ local + [fixture[0], fixture[1]]


def tray_slots(fixture: Sequence[float], count: int) -> list[np.ndarray]:
    """World xy of the `count` places goal parts take in the tray (spread along its long side)."""
    half = TRAY_HALF[0]
    return [seat_world((TRAY_XY[0] - half + (i + 0.5) * 2 * half / count, TRAY_XY[1]), fixture) for i in range(count)]


def tray_axis(fixture: Sequence[float]) -> np.ndarray:
    return seat_world((TRAY_XY[0] + 1.0, TRAY_XY[1]), fixture) - seat_world(TRAY_XY, fixture)


def _outline_mask(camera, fixture: Sequence[float], shape: tuple) -> np.ndarray:
    """The fixture's silhouette for a pose: the tall block and the low tray, each a projected box."""
    mask = np.zeros(shape, np.uint8)
    for ys, top in ((BLOCK_Y, BLOCK_TOP_Z), (TRAY_Y, TRAY_TOP_Z)):
        pts = np.array([np.r_[seat_world((x, y), fixture), z] for x in BLOCK_X for y in ys for z in (0.0, top)])
        px = np.asarray(camera.project(pts), float)
        if np.isfinite(px).all():
            cv2.fillConvexPoly(mask, cv2.convexHull(np.clip(np.round(px), -4000, 4000).astype(np.int32)), 1)
    return mask


def register_fixture(now_bgr: np.ndarray, camera, fixture: Sequence[float]) -> tuple[tuple, float, float]:
    """The fixture pose that best explains the cyan pixels of THIS view: (pose, overlap before, after).

    Seat tests are done in pixels, so each view gets the pose that lines the drawing up with its own
    picture. That absorbs a side camera left at its nominal pose and a fixture pose a few cm off."""
    hsv = cv2.cvtColor(now_bgr, cv2.COLOR_BGR2HSV)
    cyan = ((hsv[..., 0] >= fd.FIXTURE_HUE[0]) & (hsv[..., 0] <= fd.FIXTURE_HUE[1]) & (hsv[..., 1] >= fd.FIXTURE_S)
            & (hsv[..., 2] >= fd.FIXTURE_V)).astype(np.uint8)
    area = int(cyan.sum())

    def overlap(pose: Sequence[float]) -> float:
        drawn = _outline_mask(camera, pose, cyan.shape)
        union = area + int(drawn.sum()) - int((drawn & cyan).sum())
        return float((drawn & cyan).sum()) / union if union else 0.0

    start = overlap(fixture)
    if area < REGISTER_MIN_PX:
        return tuple(fixture), start, start
    best, score = tuple(float(v) for v in fixture), start
    for step, reach, turn in ((0.02, 3, 0.0), (0.005, 3, 0.0), (0.0, 0, math.radians(2.0)), (0.002, 2, 0.0), (0.0, 0, math.radians(0.7))):
        centre = best
        for i in range(-reach, reach + 1):
            for j in range(-reach, reach + 1):
                for k in (range(-4, 5) if turn else (0,)):
                    pose = (centre[0] + i * step, centre[1] + j * step, centre[2] + k * turn)
                    got = overlap(pose)
                    if got > score:
                        best, score = pose, got
    return (best, start, score) if score >= start + REGISTER_GAIN else (tuple(fixture), start, start)


# ------------------------------------------------------------------ picture differences
def change_masks(now_bgr: np.ndarray, goal_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(changed, appeared): pixels that differ between the two pictures, and those of them where metal
    is in the goal picture but not in the current one (a part arrived there)."""
    a = cv2.GaussianBlur(now_bgr, (5, 5), 0)
    b = cv2.GaussianBlur(goal_bgr, (5, 5), 0)
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    changed = cv2.morphologyEx((diff > DIFF_THRESHOLD).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    hsv_now, hsv_goal = cv2.cvtColor(a, cv2.COLOR_BGR2HSV), cv2.cvtColor(b, cv2.COLOR_BGR2HSV)
    metal_now = (hsv_now[..., 1] < METAL_MAX_S) & (hsv_now[..., 2] > METAL_MIN_V)
    metal_goal = (hsv_goal[..., 1] < METAL_MAX_S) & (hsv_goal[..., 2] > METAL_MIN_V)
    return changed, changed & metal_goal & ~metal_now


def _sample(mask: np.ndarray, camera, points3: np.ndarray) -> float | None:
    """Share of the 3D points that land on set pixels; None when most of them are outside the picture."""
    px = np.asarray(camera.project(points3), float)
    ok = np.isfinite(px).all(axis=1)
    u, v = np.round(px[ok, 0]).astype(int), np.round(px[ok, 1]).astype(int)
    inside = (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
    if inside.sum() < 0.7 * len(points3):
        return None
    return float(mask[v[inside], u[inside]].mean())


def ring_points(centre_xy: Sequence[float], z: float, r_in: float, r_out: float, n: int = 24) -> np.ndarray:
    """Points of a horizontal ring (a disc when r_in is 0) around a seat centre."""
    radii = np.linspace(r_in, r_out, 4) if r_out - r_in > 1e-4 else np.array([r_out])
    angles = np.linspace(0, 2 * math.pi, n, endpoint=False)
    pts = [(centre_xy[0] + r * math.cos(t), centre_xy[1] + r * math.sin(t), z) for r in radii for t in angles]
    return np.array(pts + [(centre_xy[0], centre_xy[1], z)] if r_in <= 0 else pts)


def _first(views: Sequence[str], test) -> tuple[float, str]:
    """The first view (wrist first) in which the test region is inside the picture: (share, view)."""
    for view in views:
        share = test(view)
        if share is not None:
            return share, view
    return 0.0, ""


def seat_evidence(appeared: Mapping[str, np.ndarray], cameras: Mapping[str, Any], poses: Mapping[str, Sequence[float]],
                  views: Sequence[str]) -> dict:
    """Per seat, how much of its test region turned to metal in the goal pictures (`poses`: the fixture
    pose registered to each view; the first view's pose gives the world position)."""
    out: dict[str, dict] = {}
    for name, nominal in BORES.items():
        xy = seat_world(nominal, poses[views[0]])
        mm = name.split("_m")[1]
        corner = fd.BOLTS["m" + mm][4] / math.sqrt(3.0)          # the matching bolt head's corner radius
        head_z = BLOCK_TOP_Z + fd.BOLTS["m" + mm][3] * 0.8
        head, view = _first(views, lambda v: _sample(appeared[v], cameras[v],
                                                     ring_points(seat_world(nominal, poses[v]), head_z, 0.0, HEAD_TEST_R)))
        rim_in = min(max(corner + 0.003, 0.019), RIM_OUTER_R - 0.002)
        rim, _ = _first(views, lambda v: _sample(appeared[v], cameras[v], ring_points(
            seat_world(nominal, poses[v]), BLOCK_TOP_Z + WASHER_T, rim_in, RIM_OUTER_R)))
        out[name] = {"head": head, "rim": rim, "view": view, "xy": xy}
    for name, nominal in POCKETS.items():
        xy = seat_world(nominal, poses[views[0]])
        flats = fd.NUTS["m" + name.split("_m")[1]][1]
        share, view = _first(views, lambda v: _sample(appeared[v], cameras[v], ring_points(
            seat_world(nominal, poses[v]), BLOCK_TOP_Z, 0.36 * flats, 0.46 * flats)))
        out[name] = {"nut": share, "view": view, "xy": xy}
    return out


def tray_evidence(appeared: Mapping[str, np.ndarray], cameras: Mapping[str, Any], poses: Mapping[str, Sequence[float]],
                  views: Sequence[str], filled: Sequence[str]) -> dict:
    """Appeared metal pixels inside the tray outline, not counting what the filled bores and pockets
    explain (a bolt head or washer on the block's top leans over the tray in the picture).

    The wrist camera looks down into the tray, so its count is used whenever it sees the tray, and only
    its outline of the part is measured. From a side camera the block can hide the tray: then the view
    that shows the most is used and nothing is measured."""
    best = {"px": 0, "view": "", "blob": None}
    for view in views:
        region = _tray_region(appeared[view].shape, cameras[view], poses[view], filled)
        if region is None:
            continue
        hits = appeared[view] & (region > 0)
        if view == "wrist":
            return {"px": int(hits.sum()), "view": view, "blob": tray_blob(appeared[view], hits, cameras[view], poses[view])}
        if int(hits.sum()) > best["px"] or not best["view"]:
            best = {"px": int(hits.sum()), "view": view, "blob": None}
    return best


def _tray_region(shape: tuple, cam, pose: Sequence[float], filled: Sequence[str]) -> np.ndarray | None:
    """Pixels of the tray floor in one view (None: the tray is not in the picture), without the pixels
    that parts seated on the block's top face can cover (a column up to a bolt head's height)."""
    hx, hy = TRAY_HALF[0] - 0.006, TRAY_HALF[1] - 0.006
    corners = [seat_world((TRAY_XY[0] + a, TRAY_XY[1] + b), pose) for a, b in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
    poly = np.asarray(cam.project(np.array([(x, y, TRAY_FLOOR_Z + 0.01) for x, y in corners])), float)
    if not np.isfinite(poly).all():
        return None
    inside = (poly[:, 0] >= 0) & (poly[:, 0] < shape[1]) & (poly[:, 1] >= 0) & (poly[:, 1] < shape[0])
    if inside.sum() < 3:
        return None
    region = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(region, np.round(poly).astype(np.int32), 1)
    reach = WASHER_OUTER_R + 0.004
    for name in filled:
        xy = seat_world({**BORES, **POCKETS}[name], pose)
        column = np.vstack([ring_points(xy, BLOCK_TOP_Z + lift, reach, reach) for lift in (0.0, 0.035)])
        px = np.asarray(cam.project(column), float)
        if np.isfinite(px).all():
            cv2.fillConvexPoly(region, cv2.convexHull(np.round(px).astype(np.int32)), 0)
    return region


def tray_blob(mask: np.ndarray, hits: np.ndarray, camera, pose: Sequence[float]) -> dict | None:
    """Measure the biggest appeared blob in the tray, in metres. A part placed in the tray lies flat in a
    known place under the wrist camera, so its outline says bolt or round part, and how big, more
    plainly than its start pose does (a bolt leaning on the block, a nut on its edge)."""
    count, labels = cv2.connectedComponents(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    inside = np.bincount(labels[hits], minlength=count)[1:]
    if count < 2 or inside.max(initial=0) < TRAY_MIN_PX:
        return None
    blob = (labels == 1 + int(np.argmax(inside))).astype(np.uint8)
    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea)
    centre = np.r_[seat_world(TRAY_XY, pose), TRAY_FLOOR_Z + 0.015]
    axis = np.r_[tray_axis(pose), 0.0]
    side = np.array([-axis[1], axis[0], 0.0])
    px = np.asarray(camera.project(np.array([centre, centre + 0.05 * axis, centre + 0.05 * side])), float)
    scale = 0.5 * (np.linalg.norm(px[1] - px[0]) + np.linalg.norm(px[2] - px[0])) / 0.05      # pixels per metre
    (_cx, _cy), (w, h), _angle = cv2.minAreaRect(outline)
    long_m, short_m = max(w, h) / scale, max(min(w, h), 1.0) / scale
    filled = np.zeros_like(blob)
    cv2.drawContours(filled, [outline], -1, 1, -1)
    hole = 1.0 - float(blob.sum()) / max(1, int(filled.sum()))
    aspect = long_m / short_m
    kind = "bolt" if (aspect >= LONG_ASPECT and hole < 0.1) else ("round" if aspect < ROUND_ASPECT else "")
    return {"kind": kind, "long": round(long_m, 3), "short": round(short_m, 3), "hole": round(hole, 2)}


def tray_identity(src: Source, blob: dict | None) -> tuple[str, str]:
    """(kind, size) of the one part that went to the tray: the detector's label of its start, unless the
    outline in the tray is plainly the other family (long bolt against round nut or washer)."""
    if blob is None or not blob["kind"] or (blob["kind"] == "bolt") == (src.kind == "bolt"):
        return src.kind, src.size
    return blob_identity(blob)


def blob_identity(blob: dict) -> tuple[str, str]:
    """(kind, size) from the outline of a part lying in the tray alone."""
    if blob["kind"] == "bolt":
        return "bolt", ("m16", "m24", "m30")[int(np.searchsorted(BOLT_LENGTH_CUTS, blob["long"]))]
    width = 0.5 * (blob["long"] + blob["short"])
    if width >= ROUND_WIDTH_CUTS[1]:
        return ("washer", "m33") if blob["hole"] >= 0.27 else ("nut", "m36")
    return "nut", ("m24", "m30")[int(width >= ROUND_WIDTH_CUTS[0])]


# ------------------------------------------------------------------ parts in the current pictures
def _own_xy(part, camera) -> tuple | None:
    """World xy from the blob centre cast onto the plane at the part's mid height (lying or flat parts);
    the detector's fitted position for bolts that stand or lean."""
    if part.kind == "bolt" and part.pose in ("standing", "leaning"):
        src = getattr(part, "origin_xyz", None)     # older detector builds have no fitted origin
        src = src if src is not None else part.xy
        return None if src is None else (float(src[0]), float(src[1]))
    mid = {"bolt": fd.BOLTS.get(part.size, (0, 0.02))[1] / 2, "nut": fd.NUTS.get(part.size, (0, 0, 0.02))[2] / 2,
           "washer": WASHER_T / 2}[part.kind]
    hit = camera.to_plane(part.centre_px, mid)
    if hit is None:
        return None if part.xy is None else (float(part.xy[0]), float(part.xy[1]))
    return float(hit[0]), float(hit[1])


def _merge(a: Source, b: Source, xy: tuple | None) -> Source:
    best = a if a.conf >= b.conf else b
    return replace(best, px={**b.px, **a.px}, masks={**b.masks, **a.masks}, moved=max(a.moved, b.moved),
                   xy=xy if xy is not None else best.xy)


def rays_meet(cam_a, px_a: Sequence[float], cam_b, px_b: Sequence[float]) -> tuple[float, np.ndarray] | None:
    """Closest approach of two views' rays through a blob centre: (gap in metres, the point between them)."""
    pa, da, pb, db = np.asarray(cam_a.pos, float), cam_a.ray(px_a), np.asarray(cam_b.pos, float), cam_b.ray(px_b)
    w, b = pa - pb, float(da @ db)
    den = 1.0 - b * b
    if den < 1e-6:
        return None
    s, t = (b * float(db @ w) - float(da @ w)) / den, (float(db @ w) - b * float(da @ w)) / den
    qa, qb = pa + s * da, pb + t * db
    return float(np.linalg.norm(qa - qb)), 0.5 * (qa + qb)


def _twin(out: list[Source], src: Source, view: str, cameras: Mapping[str, Any]) -> tuple[int | None, tuple | None]:
    """The already listed part this detection is another view of: its rays meet the other view's near
    the table (whatever the labels say), or it is the same kind at nearly the same table position."""
    best, best_gap, best_xy = None, RAYS_MEET_M, None
    for i, o in enumerate(out):
        if view in o.px:
            continue
        for other, px in o.px.items():
            meet = rays_meet(cameras[other], px, cameras[view], src.px[view])
            if meet is not None and meet[0] <= best_gap and -0.04 <= meet[1][2] <= 0.17:
                best, best_gap, best_xy = i, meet[0], (float(meet[1][0]), float(meet[1][1]))
    if best is None:
        best = next((i for i, o in enumerate(out) if o.kind == src.kind and view not in o.px and src.xy is not None
                     and o.xy is not None and math.dist(o.xy, src.xy) <= SAME_PART_M), None)
    return best, best_xy


def current_parts(now: Mapping[str, np.ndarray], changed: Mapping[str, np.ndarray], cameras: Mapping[str, Any],
                  fixture: Sequence[float], views: Sequence[str]) -> list[Source]:
    """Every kit part the classical detector sees now, one entry per physical part, with the share of its
    pixels that changed between the two pictures."""
    out: list[Source] = []
    for view in views:
        for p in fd.find_parts(now[view], cameras[view], fixture, kit_only=True):
            area = int(p.mask.sum())
            if area == 0:
                continue
            xy = _own_xy(p, cameras[view])
            src = Source(p.kind, p.size, p.part_id, float(p.conf) * VIEW_TRUST.get(view, 0.5), xy, p.pose,
                         {view: (float(p.centre_px[0]), float(p.centre_px[1]))}, {view: p.mask},
                         float((changed[view] & p.mask).sum()) / area)
            twin, met_xy = _twin(out, src, view, cameras)
            if twin is not None:
                out[twin] = _merge(out[twin], src, met_xy)
            elif view != "left" or not any(v in views for v in ("wrist", "right")):
                out.append(src)      # the left camera's lone detections are too unreliable to start a part
    return out


# ------------------------------------------------------------------ hypotheses about the tray and the table
def _segment(a: Sequence[float], b: Sequence[float], n: int = 9) -> np.ndarray:
    return np.linspace(np.asarray(a, float), np.asarray(b, float), n)


def tray_pose(size: str, appeared: Mapping[str, np.ndarray], cameras: Mapping[str, Any], poses: Mapping[str, Sequence[float]],
              views: Sequence[str], count: int) -> tuple[str, np.ndarray, dict]:
    """Does a bolt of this size stand on its head or lie along the tray in the goal pictures? Each
    hypothesis is a 3D line (the bolt's axis in its seated pose) projected into every view."""
    _pid, dia, length, head, _flats = fd.BOLTS[size]
    total = length + head
    world = tray_slots(poses[views[0]], count)
    best = {"standing": (-1.0, world[0]), "lying": (-1.0, world[0])}
    grown = {v: cv2.dilate(appeared[v].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 for v in views}

    def lines(view: str, slot: int) -> dict:
        xy, axis = tray_slots(poses[view], count)[slot], tray_axis(poses[view])
        return {"standing": _segment((xy[0], xy[1], TRAY_FLOOR_Z + 0.35 * total), (xy[0], xy[1], TRAY_FLOOR_Z + total)),
                "lying": _segment(np.r_[xy - 0.42 * total * axis, TRAY_FLOOR_Z + dia / 2],
                                  np.r_[xy + 0.42 * total * axis, TRAY_FLOOR_Z + dia / 2])}

    for slot in range(count):
        for pose in best:
            shares = [s for s in (_sample(grown[v], cameras[v], lines(v, slot)[pose]) for v in views) if s is not None]
            score = float(np.mean(shares)) if shares else 0.0
            if score > best[pose][0]:
                best[pose] = (score, world[slot])
    pose = "standing" if best["standing"][0] >= best["lying"][0] + STAND_MARGIN else "lying"
    return pose, best[pose][1], {"standing": round(best["standing"][0], 2), "lying": round(best["lying"][0], 2)}


def ring_base(washer: Source, parts: Sequence[Source], appeared: Mapping[str, np.ndarray],
              views: Sequence[str]) -> Source | None:
    """The unmoved bolt next to which metal appeared (a washer dropped around its shank), if any."""
    best, best_px = None, 0
    for view in views:
        near = cv2.dilate(appeared[view].astype(np.uint8), np.ones((3, 3), np.uint8))
        own = washer.masks.get(view)
        if own is not None:
            near[own] = 0
        for bolt in parts:
            mask = bolt.masks.get(view)
            if bolt.kind != "bolt" or bolt.moved >= MOVED_SHARE or mask is None:
                continue
            k = 2 * RING_REACH_PX + 1
            reach = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            px = int((near & reach).sum())
            if px > best_px:
                best, best_px = bolt, px
    return best if best_px >= 25 else None


# ------------------------------------------------------------------ putting it together
def _goal(src: Source | None, kind: str, size: str, seat_class: str, seat: str, pose: str, dest, on: str = "",
          evidence: dict | None = None) -> Goal:
    part_id = {"bolt": fd.BOLTS, "nut": fd.NUTS, "washer": fd.WASHERS}[kind][size][0]
    seen = src.size if (src is not None and src.size != size) else ""
    conf = 0.4 if src is None else (0.6 if seen else min(1.0, 0.5 + 0.5 * src.conf))
    return Goal(kind, size, part_id, seat_class, seat, pose, on, None if src is None else src.xy,
                {} if src is None else dict(src.px), None if dest is None else tuple(float(v) for v in dest),
                conf, seen, evidence or {})


def _take(pool: list[Source], kind: str, size: str | None = None) -> Source | None:
    """Remove and return a moved part of this kind: the wanted size first, else the only one left."""
    same = [s for s in pool if s.kind == kind]
    pick = next((s for s in same if s.size == size), None) if size else None
    if pick is None and same and (size is None or len(same) == 1):
        pick = max(same, key=lambda s: s.conf)
    if pick is not None:
        pool.remove(pick)
    return pick


def _take_washer(pool: list[Source]) -> Source | None:
    """A moved washer; failing that a moved nut that no pocket explains (from one side camera a washer
    lying flat can be taken for a nut, and only a washer shows a rim around a bore)."""
    src = _take(pool, "washer")
    if src is None:
        nut = _take(pool, "nut")
        src = None if nut is None else replace(nut, kind="washer", size=f"nut {nut.size}")
    return src


def _fixture_goals(pool: list[Source], seats: dict) -> list[Goal]:
    """Bores and pockets whose test regions filled with metal, each with the moved part that explains it.
    Pockets are matched first (they use up the nuts), bolts are listed first (the usual order)."""
    pockets = _pocket_goals(pool, seats)
    return _bore_goals(pool, seats) + pockets


def _bore_goals(pool: list[Source], seats: dict) -> list[Goal]:
    goals: list[Goal] = []
    for name in BORES:
        ev = seats[name]
        size, xy = "m" + name.split("_m")[1], ev["xy"]
        round_left = any(s.kind in ("washer", "nut") for s in pool)
        has_head, has_rim = ev["head"] >= SEAT_SHARE, ev["rim"] >= (SEAT_SHARE if round_left else RIM_ALONE_SHARE)
        note = {"head": round(ev["head"], 2), "rim": round(ev["rim"], 2), "view": ev["view"]}
        if has_rim:
            washer = _take_washer(pool)
            goals.append(_goal(washer, "washer", "m33", "washer_over_bore", name, "flat",
                               (xy[0], xy[1], BLOCK_TOP_Z + WASHER_T / 2), evidence=note))
        if has_head:
            bolt = _take(pool, "bolt", size)
            under = BLOCK_TOP_Z + (WASHER_T if has_rim else 0.0)
            goals.append(_goal(bolt, "bolt", size, "bolt_through_washer" if has_rim else "bore", name, "head_up",
                               (xy[0], xy[1], under), on="washer_m33" if has_rim else "", evidence=note))
    return goals


def _pocket_goals(pool: list[Source], seats: dict) -> list[Goal]:
    goals: list[Goal] = []
    for name in POCKETS:
        ev = seats[name]
        if ev["nut"] >= SEAT_SHARE:
            size, xy = "m" + name.split("_m")[1], ev["xy"]
            goals.append(_goal(_take(pool, "nut", size), "nut", size, "pocket", name, "flat",
                               (xy[0], xy[1], BLOCK_TOP_Z - 0.005), evidence={"nut": round(ev["nut"], 2), "view": ev["view"]}))
    return goals


def _hidden_washer(goals: list[Goal], pool: list[Source], tray_px: int, seats: dict) -> list[Goal]:
    """A washer (or a round part taken for a nut) that left the table with nothing in the tray, while a
    bolt went into a bore: it lies under that bolt's head, its rim too thin to see. Washer first, then
    the bolt through it."""
    bolts = [g for g in goals if g.seat_class == "bore"]
    pocket_hint = max(seats[name]["nut"] for name in POCKETS) >= WEAK_SHARE      # a nut may sit in a pocket after all
    left = [s for s in pool if s.kind == "washer" or (s.kind == "nut" and not pocket_hint)]
    if tray_px >= TRAY_MIN_PX or len(bolts) != 1 or not left:
        return goals
    bolt, washer = bolts[0], _take_washer(pool)
    under = _goal(washer, "washer", "m33", "washer_over_bore", bolt.seat, "flat",
                  (bolt.dest_xyz[0], bolt.dest_xyz[1], BLOCK_TOP_Z + WASHER_T / 2), evidence={"inferred": "under the bolt head"})
    through = replace(bolt, seat_class="bolt_through_washer", on="washer_m33")
    return [under if g is bolt else g for g in goals[:goals.index(bolt) + 1]] + [through] + goals[goals.index(bolt) + 1:]


def _table_goals(pool: list[Source], parts: Sequence[Source], appeared, cameras, poses, views, tray: dict) -> list[Goal]:
    """Moved parts no bore or pocket explains: into the tray (a bolt lying or standing), or a washer
    around a bolt that stays where it stands."""
    goals: list[Goal] = []
    blob = tray.get("blob")
    if tray["px"] >= TRAY_MIN_PX and not pool and blob and blob["kind"]:
        # Metal lies in the tray but no kit part was seen leaving the table (missed, or taken for clutter):
        # the outline in the tray still says what it is. Its start position stays unknown.
        kind, size = blob_identity(blob)
        xy = tray_slots(poses[views[0]], 1)[0]
        return [_goal(None, kind, size, "tray", "tray", "lying" if kind == "bolt" else "flat",
                      (xy[0], xy[1], TRAY_FLOOR_Z + 0.01), evidence={"tray_px": tray["px"], "blob": blob, "start": "not seen"})]
    if tray["px"] >= TRAY_MIN_PX and pool:
        slots = tray_slots(poses[views[0]], len(pool))
        for i, src in enumerate(list(pool)):
            pose, xy, note = "flat", slots[i], {"tray_px": tray["px"], "view": tray["view"], "blob": tray.get("blob")}
            kind, size = src.kind, src.size
            if src.kind == "bolt":
                pose, xy, scores = tray_pose(src.size, appeared, cameras, poses, views, len(slots))
                note = {**note, **scores}
            if len(slots) == 1 and pose != "standing":
                kind, size = tray_identity(src, tray.get("blob"))
                pose = "lying" if kind == "bolt" else "flat"
            z = TRAY_FLOOR_Z + (0.5 * sum(fd.BOLTS[size][2:4]) if pose == "standing" else 0.01)
            goal = _goal(src if kind == src.kind else replace(src, size=f"{src.kind} {src.size}"), kind, size,
                         "tray_standing" if pose == "standing" else "tray", "tray", pose, (xy[0], xy[1], z), evidence=note)
            goals.append(goal)
            pool.remove(src)
        return goals
    for src in sorted(pool, key=lambda s: s.kind != "washer"):
        # Only a washer fits around a bolt: metal appearing at an unmoved bolt makes the moved part a
        # washer, whatever the detector called it from one camera.
        base = ring_base(src, parts, appeared, views)
        if base is not None and not any(g.seat_class == "washer_on_bolt" for g in goals):
            head = fd.BOLTS[base.size][3]
            dest = None if base.xy is None else (base.xy[0], base.xy[1], head + WASHER_T / 2)
            seen = src if src.kind == "washer" else replace(src, size=f"{src.kind} {src.size}")
            goals.append(_goal(seen, "washer", "m33", "washer_on_bolt", "", "flat", dest, on=base.part_id,
                               evidence={"base_xy": base.xy, "base_pose": base.pose}))
            pool.remove(src)
    return goals


def _ordered(goals: list[Goal], order_hint: Sequence[Mapping] | None) -> list[Goal]:
    """Physics first (a washer goes over the bore before the bolt goes through it), then the instruction's
    order where the caller gives one (parser goals: dicts with `shape` and maybe `size_mm`)."""
    if order_hint:
        def rank(g: Goal) -> int:
            for i, h in enumerate(order_hint):
                if h.get("shape") == g.kind and h.get("size_mm") in (None, int(g.size[1:])):
                    return i
            return len(order_hint)
        goals = sorted(goals, key=rank)             # stable: unmentioned parts keep their place at the end
    out = [g for g in goals if g.seat_class != "bolt_through_washer"]
    for g in goals:
        if g.seat_class == "bolt_through_washer":
            under = next((i for i, o in enumerate(out) if o.seat_class == "washer_over_bore" and o.seat == g.seat), len(out) - 1)
            out.insert(under + 1, g)
    return out


def read_goals(now_images: Mapping[str, np.ndarray], goal_images: Mapping[str, np.ndarray],
               cameras: Mapping[str, Any], fixture: Sequence[float] | None,
               order_hint: Sequence[Mapping] | None = None, debug: dict | None = None) -> list[Goal]:
    """The goals the goal pictures show, in the order they must (or were asked to) be done.

    now_images, goal_images  view name -> BGR picture (wrist, left, right; any subset)
    cameras                  view name -> calibrated camera (project, to_plane, pos)
    fixture                  (x, y, yaw) of the fixture block; None: nothing can be read, returns []
    order_hint               the instruction parser's goals, to keep its order where physics allows
    debug                    a dict that receives the masks and the evidence, for overlays
    """
    views = [v for v in VIEW_ORDER if v in now_images and v in goal_images and v in cameras
             and now_images[v].shape == goal_images[v].shape]
    if fixture is None or not views:
        return []
    masks = {v: change_masks(now_images[v], goal_images[v]) for v in views}
    changed, appeared = {v: m[0] for v, m in masks.items()}, {v: m[1] for v, m in masks.items()}
    parts = current_parts(now_images, changed, cameras, fixture, views)
    pool = [p for p in parts if p.moved >= MOVED_SHARE]
    registered = {v: register_fixture(now_images[v], cameras[v], fixture) for v in views}
    poses = {v: r[0] for v, r in registered.items()}
    seats = seat_evidence(appeared, cameras, poses, views)
    goals = _fixture_goals(pool, seats)
    tray = tray_evidence(appeared, cameras, poses, views, sorted({g.seat for g in goals}))
    goals = _hidden_washer(goals, pool, tray["px"], seats)
    goals += _table_goals(pool, parts, appeared, cameras, poses, views, tray)
    if debug is not None:
        debug.update(changed=changed, appeared=appeared, parts=parts, seats=seats, tray=tray, unexplained=list(pool),
                     poses=poses, overlap={v: (round(r[1], 2), round(r[2], 2)) for v, r in registered.items()})
    return _ordered(goals, order_hint)


def still_open(goals: Sequence[Goal], now_images: Mapping[str, np.ndarray], goal_images: Mapping[str, np.ndarray],
               cameras: Mapping[str, Any], fixture: Sequence[float] | None) -> list[Goal]:
    """The cheap re-check, for a later look from the same arm pose: which of the goals' seats still
    differ from the goal pictures? Seat tests only (no detector, one view). A washer on a bolt has no
    fixed seat to test and is never reported."""
    views = [v for v in VIEW_ORDER if v in now_images and v in goal_images and v in cameras][:1]
    if fixture is None or not views or not goals:
        return []
    appeared = {v: change_masks(now_images[v], goal_images[v])[1] for v in views}
    poses = {v: register_fixture(now_images[v], cameras[v], fixture)[0] for v in views}
    seats = seat_evidence(appeared, cameras, poses, views)
    filled = sorted({g.seat for g in goals if g.seat in seats})
    tray_open = tray_evidence(appeared, cameras, poses, views, filled)["px"] >= TRAY_MIN_PX
    test = {"bore": "head", "bolt_through_washer": "head", "washer_over_bore": "rim", "pocket": "nut"}
    return [g for g in goals if (g.seat == "tray" and tray_open)
            or (g.seat_class in test and g.evidence.get("inferred") is None and seats[g.seat][test[g.seat_class]] >= SEAT_SHARE)]


def describe(goals: Sequence[Goal]) -> str:
    """One line for the policy's notes."""
    def one(g: Goal) -> str:
        where = g.seat or f"on {g.on}"
        extra = " standing" if g.seat_class == "tray_standing" else (f" on {g.on}" if g.on and g.seat else "")
        return f"{g.part_id} -> {where}{extra}"
    return "; ".join(one(g) for g in goals) if goals else "none"
