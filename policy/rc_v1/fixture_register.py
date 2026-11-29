"""Register the cyan fixture in one exact wrist view by matching the drawing's silhouette over a wide pose range.

The fixture keypoint network and the wrist refine (fixture_refine.FixtureRefiner.fit_pose, whose search spans
about +-1 cm / +-3 deg around its start) are trained or started for fixture poses near nominal. The engine can
draw the fixture up to +-6 cm / +-35 deg off it (the eval profile's caps), and there the keypoints go missing or
wrong. This module needs no start: the wrist camera's pose is exact (joints), so the drawing's two boxes (block
and tray, the refiner's model) are projected for poses on a coarse grid over x, y, yaw and matched to the cyan
silhouette (IoU on a 1x raster), then the refiner's score (IoU on a 3x raster plus the bores' dark-ring contrast)
is walked on shrinking steps. Pixels hidden by the open gripper's fingers are left out of the comparison, and so
are the parts of the projection outside the image (the home view cuts the fixture at its top edge).
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from .fixture_refine import (_CLOSE, _CYAN_HIGH, _CYAN_LOW, _RASTER_SCALE, _RASTER_SHIFT, FixtureRefiner, _project,
                             _signed_distance, _Silhouette)
from .geometry import CELL

NOMINAL = CELL["fixture_nominal"]
COARSE_YAW = np.arange(-40.0, 40.1, 4.0)          # degrees off nominal
COARSE_XY = np.arange(-0.075, 0.0751, 0.015)      # metres off nominal
# Walk after the coarse grid: (xy step m, yaw step deg); each stage moves to its best neighbour until none is better.
STAGES = ((.008, 2.0), (.004, 1.0), (.002, .5), (.001, .25), (.0005, .12), (.00025, .06))
_NEIGHBOURS = np.array([o for o in np.ndindex(3, 3, 3) if o != (1, 1, 1)], float) - 1.0
# The open gripper in a 640 x 360 wrist view (it rides with the camera, so these pixels do not depend on the arm's
# pose): pixels where the true fixture's projection was not cyan in 32 lean_stack survey views (16 public + 16 eval
# scenes, engine ground truth), plus the dark finger links, dilated 2 px.
FINGERS = (
    ((476, 245), (477, 253), (486, 264), (490, 265), (490, 269), (497, 279), (489, 305), (491, 315), (475, 354),
     (475, 359), (523, 359), (529, 335), (539, 338), (543, 359), (614, 359), (595, 310), (586, 296), (568, 288),
     (557, 288), (552, 293), (538, 290), (531, 283), (517, 278), (500, 261), (500, 258), (496, 257), (493, 250),
     (485, 245)),
    ((245, 212), (230, 213), (212, 247), (200, 247), (193, 253), (185, 266), (175, 266), (161, 273), (159, 283),
     (161, 284), (162, 292), (150, 294), (145, 289), (132, 289), (127, 293), (121, 294), (115, 300), (106, 359),
     (160, 359), (160, 339), (169, 336), (173, 337), (183, 359), (243, 359), (242, 354), (220, 321), (224, 315),
     (248, 249)),
)


# Silhouette edge inset (px). fixture_refine tightens the cyan mask by 0.75 px for JPEG chroma spill, but the engine
# encodes 4:4:4 (rc_engine/schema.py _jpeg_b64, subsampling=0): no spill, and that inset biases the fit by ~2 mm
# (raw engine JPEGs, true pose: survey view median 2.0 -> 0.3 mm, home view 1.8 -> 0.3 mm with 0).
EDGE_INSET_PX = 0.0


class _Sil(_Silhouette):
    """fixture_refine._Silhouette with its own edge inset."""

    def __init__(self, rgb, mask, origin, inset=EDGE_INSET_PX):
        self.mask = mask
        self.origin = origin
        self.distance = _signed_distance(mask) + inset
        hi = cv2.resize(self.distance, None, fx=_RASTER_SCALE, fy=_RASTER_SCALE, interpolation=cv2.INTER_LINEAR)
        self.raster = (hi < 0.0).astype(np.uint8)
        self.area = cv2.countNonZero(self.raster)
        self.canvas = np.zeros_like(self.raster)
        self.gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def finger_mask(h: int = 360, w: int = 640) -> np.ndarray:
    mask = np.zeros((h, w), np.uint8)
    if (h, w) == (360, 640):
        for poly in FINGERS:
            cv2.fillPoly(mask, [np.array(poly, np.int32)], 1)
    return mask


class _View:
    """The fixture's cyan in one image, cropped, with the visible-pixel mask (in the image, not occluded)."""

    def __init__(self, rgb, occluded):
        self.ok = False
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        cyan = cv2.morphologyEx(cv2.inRange(hsv, _CYAN_LOW, _CYAN_HIGH), cv2.MORPH_CLOSE, _CLOSE)
        contours, _ = cv2.findContours(cyan, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) >= 150]
        if not contours:
            return
        main = max(contours, key=cv2.contourArea)
        if cv2.contourArea(main) < 500:
            return
        mx, my, mw, mh = cv2.boundingRect(main)
        keep = [c for c in contours if (lambda b: b[0] < mx + mw + 60 and mx < b[0] + b[2] + 60
                                        and b[1] < my + mh + 60 and my < b[1] + b[3] + 60)(cv2.boundingRect(c))]
        pts = np.concatenate(keep).reshape(-1, 2)
        H, W = cyan.shape
        x0, y0 = np.maximum(pts.min(axis=0) - 45, 0)
        x1, y1 = np.minimum(pts.max(axis=0) + 46, [W, H])
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.drawContours(mask, [c - [x0, y0] for c in keep], -1, 1, cv2.FILLED)
        occ = occluded[y0:y1, x0:x1] if occluded is not None else np.zeros_like(mask)
        mask[occ > 0] = 0
        self.sil = _Sil(rgb[y0:y1, x0:x1], mask, np.array([x0, y0]))
        self.visible = (1 - occ).astype(np.uint8)
        self.visible3 = cv2.resize(self.visible, (self.sil.raster.shape[1], self.sil.raster.shape[0]),
                                   interpolation=cv2.INTER_NEAREST)
        self.area1 = int(mask.sum())
        self.canvas1 = np.zeros_like(mask)
        # The whole image (for the share of the projected fixture that is in view and not occluded).
        self.image_visible = (1 - occluded).astype(np.uint8) if occluded is not None else np.ones((H, W), np.uint8)
        self.ok = True

    def coarse_iou(self, uv):
        self.canvas1.fill(0)
        for corners in uv - self.sil.origin:
            cv2.fillConvexPoly(self.canvas1, cv2.convexHull(np.rint(corners).astype(np.int32)), 1)
        inter = int(np.count_nonzero(self.canvas1 & self.sil.mask))
        return inter / max(1, int(np.count_nonzero(self.canvas1 & self.visible)) + self.area1 - inter)

    def fine_iou(self, uv):
        sil, canvas = self.sil, self.sil.canvas
        canvas.fill(0)
        coords = np.rint(((uv - sil.origin + 0.5) * _RASTER_SCALE - 0.5) * (1 << _RASTER_SHIFT)).astype(np.int32)
        for corners in coords:
            cv2.fillConvexPoly(canvas, cv2.convexHull(corners), 1, cv2.LINE_8, _RASTER_SHIFT)
        inter = cv2.countNonZero(cv2.bitwise_and(canvas, sil.raster))
        union = cv2.countNonZero(cv2.bitwise_and(canvas, self.visible3)) + sil.area - inter
        return inter / max(union, 1)

    def in_view(self, uv):
        """Share of the projected fixture (union of the two boxes) that lies in the image and is not occluded."""
        H, W = self.image_visible.shape
        lo = np.floor(uv.reshape(-1, 2).min(axis=0)).astype(int) - 2
        hi = np.ceil(uv.reshape(-1, 2).max(axis=0)).astype(int) + 2
        canvas = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
        for corners in uv - lo:
            cv2.fillConvexPoly(canvas, cv2.convexHull(np.rint(corners).astype(np.int32)), 1)
        total = int(canvas.sum())
        cx0, cy0 = max(0, -lo[0]), max(0, -lo[1])
        cx1, cy1 = min(canvas.shape[1], W - lo[0]), min(canvas.shape[0], H - lo[1])
        if cx1 <= cx0 or cy1 <= cy0 or total == 0:
            return 0.0
        inside = canvas[cy0:cy1, cx0:cx1] & self.image_visible[lo[1] + cy0:lo[1] + cy1, lo[0] + cx0:lo[0] + cx1]
        return float(inside.sum()) / total


class FixtureRegistration:
    def __init__(self, refiner: FixtureRefiner | None = None):
        self.refiner = refiner or FixtureRefiner(CELL)
        self.last: dict = {}

    def _score(self, view, cam, pose):
        uv = _project(self.refiner.boxes, cam, pose)
        if not np.isfinite(uv).all():
            return -1.0, 0.0
        iou = view.fine_iou(uv)
        return iou + .008 * view.sil.bore_contrast(_project(self.refiner.rings, cam, pose)), iou

    def register(self, rgb: np.ndarray, cam, occluded: np.ndarray | None = None, min_iou: float = 0.88,
                 check=None):
        """(x, y, yaw) from the RGB image `rgb` seen by the exact camera `cam`, or None when the silhouette does not
        fit. `check`: a pose to score on the same silhouette (self.last["check_iou"], -1 when it cannot be)."""
        t0 = time.monotonic()
        self.last = {}
        if rgb is None or rgb.shape != (cam.h, cam.w, 3):
            self.last = {"why": "image size"}
            return None
        view = _View(rgb, occluded)
        if not view.ok:
            self.last = {"why": "no cyan silhouette"}
            return None
        boxes = self.refiner.boxes
        best, best_iou = None, -1.0
        for dyaw in COARSE_YAW:
            yaw = NOMINAL["yaw"] + math.radians(dyaw)
            for dx in COARSE_XY:
                for dy in COARSE_XY:
                    pose = (NOMINAL["x"] + dx, NOMINAL["y"] + dy, yaw)
                    uv = _project(boxes, cam, pose)
                    if not np.isfinite(uv).all():
                        continue
                    s = view.coarse_iou(uv)
                    if s > best_iou:
                        best, best_iou = np.array(pose), s
        if best is None or best_iou < 0.5:
            self.last = {"why": "coarse fit", "coarse_iou": round(best_iou, 3)}
            return None
        best_score, iou = self._score(view, cam, best)
        evals = 0
        for xy_step, yaw_step in STAGES:
            step = np.array([xy_step, xy_step, math.radians(yaw_step)])
            for _ in range(12):
                cands = best + _NEIGHBOURS * step
                scored = [self._score(view, cam, c) for c in cands]
                evals += len(cands)
                k = int(np.argmax([s for s, _ in scored]))
                if scored[k][0] <= best_score:
                    break
                best, (best_score, iou) = cands[k], scored[k]
        in_view = view.in_view(_project(boxes, cam, best))
        self.last = {"coarse_iou": round(best_iou, 3), "iou": round(iou, 4), "in_view": round(in_view, 2),
                     "evals": evals, "ms": round(1000 * (time.monotonic() - t0))}
        if check is not None:
            c = np.asarray(check, float)
            self.last["check_iou"] = round(self._score(view, cam, c)[1], 4) if np.isfinite(c).all() else -1.0
        if iou < min_iou:
            self.last["why"] = "low iou"
            return None
        return tuple(float(v) for v in best)
