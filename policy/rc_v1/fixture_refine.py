"""Register the cyan fixture from RGB, using the wrist as the world reference."""

from __future__ import annotations

import os

import cv2
import numpy as np

_CYAN_LOW = (80, 75, 40)
_CYAN_HIGH = (114, 255, 255)
_RASTER_SCALE = 3
# Mask tightening for JPEG chroma spill. The engine encodes 4:4:4 (schema._jpeg_b64 subsampling=0), and on its raw
# JPEGs this 0.75 px biases the wrist fit: 40 eval-profile home views (engine truth), keypoints + refine worst bore
# 0.9-2.6 mm at 0.75, 0.1-0.6 mm at 0 (natalie/stack-eval). RC_REFINE_INSET overrides it (measurement switch).
_EDGE_INSET_PX = float(os.environ.get("RC_REFINE_INSET", ".75"))
_RASTER_SHIFT = 4
_CV_AXES = np.diag([1.0, -1.0, -1.0])
_WRIST_STAGES = ((.004, 1.2, 2), (.002, .6, 1), (.001, .3, 1), (.0005, .2, 1), (.00025, .1, 1))
_CLOSE = np.ones((3, 3), np.uint8)


def _rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _box(x0, x1, hy, height):
    return np.array([(x, y, z) for z in (0.0, height)
                     for x, y in ((x0, -hy), (x1, -hy), (x1, hy), (x0, hy))])


def _camera_matrix(camera):
    return np.array([[camera.f, 0, (camera.w - 1) / 2],
                     [0, camera.f, (camera.h - 1) / 2], [0, 0, 1]])


def _camera_relative(camera, pose):
    rotation = _CV_AXES @ camera.rot.T
    rvec = cv2.Rodrigues(rotation @ _rz(pose[2]))[0].ravel()
    origin = np.array([pose[0], pose[1], 0.0])
    return rvec, rotation @ (origin - camera.pos)


def _camera_from_relative(nominal, pose, rvec, tvec):
    rotation = cv2.Rodrigues(rvec)[0] @ _rz(pose[2]).T
    pos = np.array([pose[0], pose[1], 0.0]) - rotation.T @ tvec
    fovy = np.rad2deg(2 * np.arctan(nominal.h / (2 * nominal.f)))
    return type(nominal)(pos, rotation.T @ _CV_AXES, fovy, nominal.w, nominal.h)


def _project(points, camera, pose):
    return camera.project(points @ _rz(pose[2]).T + [pose[0], pose[1], 0.0])


def _sample(image, uv):
    return cv2.remap(image, uv.astype(np.float32).reshape(-1, 1, 2), None, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).ravel()


def _signed_distance(mask):
    outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # The boundary is halfway between adjacent foreground and background centres.
    return outside - inside - .5 * (1 - 2 * mask.astype(np.float32))


class _Silhouette:
    def __init__(self, rgb, mask, origin):
        self.mask = mask
        self.origin = origin
        self.distance = _signed_distance(mask) + _EDGE_INSET_PX
        # JPEG chroma spills beyond the physical edge. Tighten the mask by a
        # fraction of a pixel using the distance field and keep a fine raster.
        distance_hi = cv2.resize(self.distance, None, fx=_RASTER_SCALE, fy=_RASTER_SCALE,
                                 interpolation=cv2.INTER_LINEAR)
        self.raster = (distance_hi < 0.0).astype(np.uint8)
        self.area = cv2.countNonZero(self.raster)
        self.canvas = np.zeros_like(self.raster)
        self.gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    def iou(self, boxes_uv):
        self.canvas.fill(0)
        # Keep the pixel centres in the same coordinate convention at both resolutions.
        coords = (boxes_uv - self.origin + 0.5) * _RASTER_SCALE - 0.5
        coords = np.rint(coords * (1 << _RASTER_SHIFT)).astype(np.int32)
        for corners in coords:
            hull = cv2.convexHull(corners)
            cv2.fillConvexPoly(self.canvas, hull, 1, cv2.LINE_8, _RASTER_SHIFT)
        intersection = cv2.countNonZero(cv2.bitwise_and(self.canvas, self.raster))
        union = cv2.countNonZero(self.canvas) + self.area - intersection
        return intersection / max(union, 1)

    def bore_contrast(self, rings_uv):
        inner, outer = (ring - self.origin for ring in rings_uv)
        height, width = self.mask.shape
        valid = ((inner >= 1) & (outer >= 1) & (inner < [width - 2, height - 2])
                 & (outer < [width - 2, height - 2])).all(axis=1)
        if np.count_nonzero(valid) < 12:
            return 0.0
        contrast = _sample(self.gray, outer[valid]) - _sample(self.gray, inner[valid])
        return float(np.clip(np.maximum(contrast, 0).mean() / 70, 0, 1))


def _observe(rgb, projected):
    """Find the connected cyan outline near the projected fixture and crop it."""
    if rgb is None or not np.isfinite(projected).all():
        return None
    height, width = rgb.shape[:2]
    uv = projected.reshape(-1, 2)
    lo = np.maximum(np.floor(uv.min(axis=0)).astype(int) - 42, 0)
    hi = np.minimum(np.ceil(uv.max(axis=0)).astype(int) + 43, [width, height])
    if np.any(hi - lo < 15):
        return None
    x0, y0 = lo
    x1, y1 = hi
    hsv = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2HSV)
    cyan = cv2.inRange(hsv, _CYAN_LOW, _CYAN_HIGH)
    cyan = cv2.morphologyEx(cyan, cv2.MORPH_CLOSE, _CLOSE)
    contours, _ = cv2.findContours(cyan, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    outline = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(outline)
    clipped_by_crop = ((x == 0 and x0 > 0) or (y == 0 and y0 > 0)
                       or (x + w == x1 - x0 and x1 < width)
                       or (y + h == y1 - y0 and y1 < height))
    if clipped_by_crop or cv2.contourArea(outline) < 500:
        return None
    # The recessed floor and walls are cyan too. Keep the external shape and
    # score dark bores separately, so logos and specular holes do not erase it.
    mask = np.zeros_like(cyan)
    cv2.drawContours(mask, [outline], -1, 1, cv2.FILLED)
    return _Silhouette(rgb[y0:y1, x0:x1], mask, lo)


def _outside(points, hull):
    edges = np.roll(hull, -1, axis=0) - hull
    delta = points[:, None, :] - hull[None, :, :]
    cross = edges[:, 0] * delta[..., 1] - edges[:, 1] * delta[..., 0]
    return np.any(cross < 0.0, axis=1)  # OpenCV's default hull order is counterclockwise.


def _camera_cost(residual):
    return float(np.mean(np.sqrt(1.0 + (residual / 1.5) ** 2) - 1.0))


class FixtureRefiner:
    """Geometry comes from the policy's cell drawing. Camera objects use Camera's API."""

    def __init__(self, cell):
        hx, hy = cell["half_footprint"]
        seats = cell["seats_nominal_world"]
        nominal = cell["fixture_nominal"]
        nominal_xy = [nominal["x"], nominal["y"]]
        inverse = _rz(nominal["yaw"])[:2, :2].T

        def seat_xy(seat):
            return inverse @ (np.asarray(seat["xy"]) - nominal_xy)

        tray = seats["tray"]
        split = seat_xy(tray)[0] + tray["half"][0]
        self.boxes = np.array([_box(-hx, split, hy, tray["top_z"]),
                               _box(split, hx, hy, cell["block_top_z"])])
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = np.column_stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)])
        rings = []
        for name, seat in seats.items():
            if name.startswith("bore_"):
                centre = np.r_[seat_xy(seat), seat["top_z"]]
                radius = seat["diameter"] / 2
                rings.append([centre + radius * .70 * ring,
                              centre + (radius + seat["chamfer"] * .70) * ring])
        self.rings = np.concatenate(rings, axis=1)
        self._fractions = np.linspace(.05, .95, 13)[:, None]

    def fit_pose(self, wrist_rgb, wrist, initial):
        """Fit x, y, yaw from wrist RGB and joint-derived extrinsics."""
        if initial is None or wrist_rgb is None or wrist_rgb.shape != (wrist.h, wrist.w, 3):
            return initial
        mask = _observe(wrist_rgb, _project(self.boxes, wrist, initial))
        if mask is None:
            return initial

        def score(pose):
            iou = mask.iou(_project(self.boxes, wrist, pose))
            return iou + .008 * mask.bore_contrast(_project(self.rings, wrist, pose)), iou

        best = np.asarray(initial, float)
        start_score, best_iou = score(best)
        best_score = start_score
        for xy_step, yaw_step, radius in _WRIST_STAGES:
            step = np.array([xy_step, xy_step, np.deg2rad(yaw_step)])
            centre = best
            for offset in np.ndindex(*(2 * radius + 1,) * 3):
                if offset == (radius,) * 3:
                    continue
                candidate = centre + (np.asarray(offset) - radius) * step
                candidate_score, iou = score(candidate)
                if candidate_score > best_score:
                    best, best_score, best_iou = candidate, candidate_score, iou
        if best_iou < .85 or best_score < start_score + .0015:
            return initial
        return tuple(best.tolist())

    def _silhouette_points(self, corners):
        """Sample visible 3D edges of the union, excluding tray/block overlaps."""
        hulls = [cv2.convexHull(uv.astype(np.float32), returnPoints=False).ravel()
                 for uv in corners]
        points = []
        for i, indices in enumerate(hulls):
            vertices = self.boxes[i, indices]
            other_hull = corners[1 - i, hulls[1 - i]]
            for j, start in enumerate(vertices):
                end = vertices[(j + 1) % len(vertices)]
                uv0 = corners[i, indices[j]]
                uv1 = corners[i, indices[(j + 1) % len(indices)]]
                if np.linalg.norm(uv1 - uv0) < 6:
                    continue
                edge_uv = uv0 + self._fractions * (uv1 - uv0)
                keep = _outside(edge_uv, other_hull)
                points.extend((start + self._fractions * (end - start))[keep])
        return np.asarray(points, dtype=float).reshape(-1, 3)

    def calibrate_right(self, rgb, nominal, pose, fallback):
        """Fit right extrinsics relative to the wrist-anchored fixture, or keep fallback."""
        if pose is None or rgb is None or rgb.shape != (nominal.h, nominal.w, 3):
            return fallback
        mask = _observe(rgb, _project(self.boxes, nominal, pose))
        if mask is None:
            return fallback
        x, y, w, h = cv2.boundingRect(mask.mask)
        height, width = mask.mask.shape
        if x < 2 or y < 2 or x + w > width - 2 or y + h > height - 2:
            return fallback

        matrix = _camera_matrix(nominal)

        def project(points, params):
            return cv2.projectPoints(points.reshape(-1, 3), params[:3], params[3:], matrix, None)

        def corners(params):
            return project(self.boxes, params)[0].reshape(2, 8, 2)

        params = np.concatenate(_camera_relative(nominal, pose))
        uv = corners(params).reshape(-1, 2)
        centre = np.array([x + (w - 1) / 2, y + (h - 1) / 2]) + mask.origin
        shift = centre - (uv.min(axis=0) + uv.max(axis=0)) / 2
        params[3:5] += shift * params[5] / nominal.f

        distance = mask.distance
        dy, dx = np.gradient(distance)
        for _ in range(15):
            points = self._silhouette_points(corners(params))
            if len(points) < 24:
                return fallback
            uv, jac = project(points, params)
            uv = uv.reshape(-1, 2) - mask.origin
            residual = _sample(distance, uv)
            weights = (1.0 + (residual / 1.5) ** 2) ** -.25
            gradient = np.column_stack([_sample(dx, uv), _sample(dy, uv)])
            jac = np.einsum("ij,ijk->ik", gradient, jac[:, :6].reshape(-1, 2, 6))
            jac *= weights[:, None]
            update, _, rank, _ = np.linalg.lstsq(jac, -weights * residual, rcond=1e-4)
            if rank < 6 or not np.isfinite(update).all():
                return fallback
            if np.linalg.norm(update) < 1e-5:
                break
            cost = _camera_cost(residual)
            for scale in (1.0, .5, .25, .125):
                trial = params + scale * update
                trial_uv = project(points, trial)[0].reshape(-1, 2) - mask.origin
                if _camera_cost(_sample(distance, trial_uv)) < cost:
                    params = trial
                    break
            else:
                break

        fit = _camera_from_relative(nominal, pose, params[:3], params[3:])
        pos_delta = np.linalg.norm(fit.pos - nominal.pos)
        angle_delta = np.linalg.norm(cv2.Rodrigues(fit.rot @ nominal.rot.T)[0])
        fit_iou = mask.iou(corners(params))
        fallback_uv = _project(self.boxes, fallback, pose)
        fallback_iou = mask.iou(fallback_uv) if np.isfinite(fallback_uv).all() else 0.0
        if fit_iou < .90 or fit_iou < fallback_iou + .002 or pos_delta > .06 or angle_delta > np.deg2rad(8):
            return fallback
        return fit
