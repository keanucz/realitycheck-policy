"""Wrist search: a goal's part that no view finds is looked for with the exact wrist camera before the goal
is skipped.

From the home look pose the wrist camera sees the table only up to x ~ 0.72 m; the right camera sees little of
the far / far-right strip (x > 0.8, y < -0.3) and the left one sees it at a grazing 2-3 px/cm. A domain sweep
(natalie/domain-sweep, reports/domain_sweep) found parts there succeed 5 of 92: the goal is skipped as
"look failed". The search moves the wrist through at most MAX_POSES survey poses, ordered by prior:

  1. where the goal pictures saw the part lie now (goal_reader's now_xy), from close;
  2. "far": one wide forward look that covers x 0.5..0.95, y -0.56..0.1 at 4.5-6 px/cm;
  3. "right": the right edge and near-right corner (x 0.3..0.8, y -0.56..0), which the home wrist view only
     sees at its border.

A pose whose look-at point an earlier search view already covered is skipped. Each pose comes from survey.py's
pieces (natalie/survey-layer: the home tool rotation turned about the horizontal axis across the camera's
view, the camera put `distance` back along its ray, checked by survey.simulate: the Mover's IK steps with its
J1/J3 clips and the safety box with a 4 cm extra margin). The Mover runs the motion with its own flange speed
cap and safety checks. The policy detects at each pose with the same detectors (network, then the classical
detector in the wrist view when short), merges with what the home look saw (one part within 3 cm, the wrist
estimate kept) and stops as soon as its usual choice finds the part with confidence; then it goes back to
the home look pose and the normal plan continues from there.

RC_WRIST_SEARCH=0 turns it off.
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import survey as sv
from .geometry import CELL

SEARCH = os.environ.get("RC_WRIST_SEARCH", "1") == "1"   # on: measured net positive (see the commit)
# Also search when the look pose's only hit is weak (RC_WRIST_SEARCH_WEAK=1): a network detection under
# WEAK_CONF or a classical one cut by the image border. The hit stays the answer unless the search finds better.
WEAK = os.environ.get("RC_WRIST_SEARCH_WEAK", "0") == "1"
WEAK_CONF = 0.35
MAX_POSES = 3
MIN_STEPS_LEFT = 450        # a search only when this many of the 1200 steps remain (a plan needs ~300-450 after it)
POSE_LIMIT = 90             # most steps per survey move (the Mover's own stop; the look happens from wherever it got)
HOME_TOL = 0.06             # rad: the arm counts as at the home look pose within this on every joint
REACH_X = 0.92              # metres: a part this far out cannot be picked (the vertical tool's flange would leave
                            # the safety box at x 0.93: far_front approaches timed out at x 0.932), so no search
                            # goes for it
FOUND_CONF = 0.5            # a network detection at least this confident ends the search (classical: seen whole)
SAME_PART = 0.03            # metres: estimates this close are one physical part (as in the policy's _choose)
COVER_MARGIN_PX = 40        # a point counts as seen by a view this far inside its border ...
COVER_DENSITY = 3.0         # ... at this many pixels per cm of table or more
# (name, look-at point on the table, tilts in degrees: + turns the camera from its 23 deg backward mount towards
# straight down, distances in metres); the first combination survey.simulate reaches wins.
REGIONS = (("far", (0.80, -0.40), (10, 0, 20), (0.55, 0.50)),
           ("right", (0.60, -0.50), (0, 10, -10), (0.50, 0.45)))
PRIOR_TILTS, PRIOR_DISTANCES = (10, 0, 20, -10), (0.45, 0.50, 0.42)


def at_home(q) -> bool:
    return bool(np.max(np.abs(np.asarray(q, float) - np.asarray(CELL["home_q"], float))) <= HOME_TOL)


def _frame(kin):
    """The wrist camera's offset and view direction in the tool frame, the home tool rotation and the
    horizontal axis across the camera's home view (turning about it tilts the view forward or back)."""
    home = np.asarray(CELL["home_q"], float)
    kin.set_joints(home)
    rot0, grip0 = kin.rotation(), kin.grip_point(1.0)
    cam = kin.wrist_camera()
    c_local = rot0.T @ (cam.pos - grip0)
    v_local = rot0.T @ (-cam.rot[:, 2])
    v = rot0 @ v_local
    h = np.array([v[0], v[1], 0.0]) / max(float(np.hypot(v[0], v[1])), 1e-9)
    return c_local, v_local, rot0, np.cross([0.0, 0.0, 1.0], h)


def density(cam, xy, z: float = 0.01, margin: float = COVER_MARGIN_PX) -> float:
    """Pixels per cm of table at `xy` in `cam`'s view, 0 when it is not well inside the image."""
    p = np.array([xy[0], xy[1], z], float)
    uv = cam.project(p)
    if not np.all(np.isfinite(uv)) or not (margin <= uv[0] <= cam.w - 1 - margin and margin <= uv[1] <= cam.h - 1 - margin):
        return 0.0
    du = cam.project(p + np.array([0.01, 0.0, 0.0])) - uv
    dv = cam.project(p + np.array([0.0, 0.01, 0.0])) - uv
    return float(min(np.linalg.norm(du), np.linalg.norm(dv)))


TABLE_MIDDLE = (0.62, -0.20)   # look-at points near the table's edge move towards here until the arm can reach
SHIFTS = (0.0, 0.06, 0.12)     # metres (the safety box keeps the wrist from hanging over the y = -0.56 edge)


def search_pose(kin, q, point, tilts, distances, min_z: float = sv.SURVEY_MIN_Z):
    """(grip-point target, tool rotation, simulated steps) for a wrist look that has table point `point` well
    in view (looking at it, else at a point up to 12 cm nearer the table's middle), or None. Leaves the
    kinematic twin at `q`."""
    c_local, v_local, rot0, side = _frame(kin)
    toward = np.asarray(TABLE_MIDDLE, float) - np.asarray(point, float)
    toward = toward / max(float(np.linalg.norm(toward)), 1e-9)
    best = None
    for shift in SHIFTS:
        look = np.asarray(point, float) + shift * toward
        p = np.array([look[0], look[1], 0.01], float)
        for tilt in tilts:
            rot = sv._rodrigues(side, math.radians(tilt)) @ rot0
            for d in distances:
                grip = p - d * (rot @ v_local) - rot @ c_local
                if grip[2] < min_z:
                    continue
                ok, n, qf = sv.simulate(kin, q, grip, rot, 1.0)
                if ok and density(kin.wrist_camera(qf), point) >= COVER_DENSITY:
                    best = (grip, rot, n)
                    break
            if best is not None:
                break
        if best is not None:
            break
    kin.set_joints(q)
    return best


def plan(kin, q, prior_xy=None) -> list[tuple[str, np.ndarray, np.ndarray, tuple]]:
    """The survey poses to try, in order: [(name, grip target, tool rotation, look-at xy)]."""
    out = []
    if prior_xy is not None:
        pose = search_pose(kin, q, prior_xy, PRIOR_TILTS, PRIOR_DISTANCES)
        if pose is not None:
            out.append(("prior", pose[0], pose[1], tuple(float(v) for v in prior_xy)))
    for name, point, tilts, dists in REGIONS:
        if len(out) >= MAX_POSES:
            break
        pose = search_pose(kin, q, point, tilts, dists)
        if pose is not None:
            out.append((name, pose[0], pose[1], point))
    return out


def merge(pool: list, new: list, same: float = SAME_PART) -> list:
    """`pool` with the search view's estimates: one physical part within `same` keeps the new (wrist) one."""
    out = list(pool)
    for e in new:
        hit = [i for i, o in enumerate(out) if np.linalg.norm(np.asarray(o.xy, float) - np.asarray(e.xy, float)) <= same]
        if hit:
            out[hit[0]] = e
        else:
            out.append(e)
    return out


def reachable(est) -> bool:
    return float(np.asarray(est.xy, float)[0]) < REACH_X


def confident(est) -> bool:
    if est is None:
        return False
    if getattr(est, "detector", "network") == "classical":
        return not getattr(est, "truncated", False)
    return float(est.conf) >= FOUND_CONF


def weak(est) -> bool:
    """A look-pose hit worth a wrist search (RC_WRIST_SEARCH_WEAK=1 only)."""
    if not WEAK or est is None:
        return False
    if getattr(est, "detector", "network") == "classical":
        return bool(getattr(est, "truncated", False))
    return float(est.conf) < WEAK_CONF
