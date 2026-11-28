"""Lay a leaning or standing bolt flat on a clear spot of the table, so the policy can re-look and pick it lying.

Some hidden-pattern plans only start from a lying bolt: standing a bolt on its head in the tray
(hidden_stand: from Keanu's leaning grasp the bolt sits ~55 deg tilted in the hand and no head-down pose
passes the safety checks) and putting it through the washer (insert_plan declines standing starts).
Tika's privileged expert (tikadevin/modal-vla-ik, experiments/modal_rc/expert.py) solves these by laying
the bolt flat first and re-picking it. This is that first step for rc_v1's unmodified Mover:

  pick      Keanu's grasp for the pose it has (bolt_strategies.leaning_grasp / standing_grasp + pick_stages,
            the runner's grasp check after "lift")
  lay down  bolt_strategies.place_stages' tilted release (tip the bolt past its tip-over angle with the head
            just above the floor, open: it falls flat the way it leans), aimed at a clear spot of the table
            instead of the tray: away from the fixture block (and its tray) and from every other part seen,
            inside the reach the lying plans were run at
  retreat   lift the open fingers straight up

The policy then returns home, looks again and runs its normal lying-bolt plan for the same goal.
seat-free: fixture = (x, y, yaw) of the fixture, obstacles = world xy of the other parts seen.
"""
from __future__ import annotations

import math

import numpy as np

from . import bolt_strategies as bs
from .geometry import CELL
from .insert_plan import _Path
from .strategy import REACHED, TURNED

FIXTURE_HALF = np.asarray(CELL["half_footprint"], float)   # block footprint half-size, fixture frame (x, y)
SPOT_XS = np.round(np.arange(0.56, 0.821, 0.02), 3)          # fallen bolt's middle: where lying bolts are picked from
SPOT_YS = np.round(np.arange(-0.18, -0.401, -0.02), 3)
LINES = ((1.0, 0.0), (0.0, 1.0), (math.sqrt(.5), math.sqrt(.5)), (math.sqrt(.5), -math.sqrt(.5)))
FIXTURE_CLEAR = 0.045    # metres between the fallen bolt's centre line and the block's outline
PART_CLEAR = 0.065       # and any other part's centre (a nut or washer is up to 33 mm in radius)
END_MARGIN = 0.015       # the fallen bolt's extent is taken this much longer at each end (it slides as it lands)
MAX_REACH = 0.86         # spot no further than this from the base (lying spawns are at 0.71 to 0.77)
PREFERRED = np.array([0.68, -0.27])   # between the two lying spawns the hidden tasks use (0.69,-0.17) / (0.67,-0.36)
TRAVEL_WEIGHT = 0.5      # cost per metre the hand travels from the pick to the spot
WAIT_STEPS = 12          # the open-wide wait after the retreat (the home move that follows keeps it open)
HELD_OPENING = 0.30      # gripper opening while it holds a bolt (0.2 to 0.33): sets the grip point for the checks
FOLLOW_ITERS = 260       # IK steps a checked stage may take to converge
CHECK_EVERY = 3          # safety-check every this many IK steps
MAX_CHECKED = 40         # candidates whose motion is checked before giving up
APPROACH_ZS = (0.17, 0.23)   # grip-point hover heights tried over the bolt when Keanu's lower one has no safe way


def fixture_gap(xy, fixture) -> float:
    """Distance of world xy from the fixture block's footprint (negative inside)."""
    x, y, yaw = (float(v) for v in fixture)
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = float(xy[0]) - x, float(xy[1]) - y
    local = np.array([c * dx + s * dy, -s * dx + c * dy])
    d = np.abs(local) - FIXTURE_HALF
    outside = float(np.linalg.norm(np.maximum(d, 0.0)))
    return outside if outside > 0 else float(np.max(d))


def spots(drawing, fixture, obstacles, start_xy) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Clear (cost, middle xy, unit line xy) candidates for the fallen bolt, cheapest first."""
    half = 0.5 * drawing.head_to_tip + bs.FALL_SLIDE + END_MARGIN
    obstacles = [np.asarray(o, float)[:2] for o in obstacles]
    start_xy = np.asarray(start_xy, float)[:2]
    out = []
    for x in SPOT_XS:
        for y in SPOT_YS:
            mid = np.array([x, y])
            if np.linalg.norm(mid) > MAX_REACH:
                continue
            for line in LINES:
                line = np.asarray(line, float)
                pts = [mid + t * line for t in np.linspace(-half, half, 9)]
                fgap = min(fixture_gap(p, fixture) for p in pts)
                if fgap < FIXTURE_CLEAR:
                    continue
                ogap = min((float(np.linalg.norm(p - o)) for p in pts for o in obstacles), default=1.0)
                if ogap < PART_CLEAR:
                    continue
                cost = (float(np.linalg.norm(mid - PREFERRED)) + TRAVEL_WEIGHT * float(np.linalg.norm(mid - start_xy))
                        - 0.3 * min(ogap, 0.15) - 0.2 * min(fgap, 0.10))
                out.append((cost, mid, line))
    out.sort(key=lambda c: c[0])
    return out


def _follow(path, q, opening, target, rotation):
    """Joints after the runner's own IK steps (Kinematics.step_towards) carry the grip point to `target`,
    or None if the way leaves the J1/J3 ranges, the safety box or self-collides (insert_plan._Path.safe)."""
    kin = path.kin
    q = np.asarray(q, float).copy()
    for i in range(FOLLOW_ITERS):
        dq, dist, turn = kin.step_towards(q, opening, target, rotation)
        if dist < REACHED and turn < TURNED:
            return q if path.safe(q) else None
        q = q + dq
        if i % CHECK_EVERY == 0 and not path.safe(q):
            return None
    return None


def _feasible(path, q, stages, opening) -> bool:
    """Do these stages (fixed or lazy targets, resolved with an empty log) all converge safely from q?"""
    for st in stages:
        target = st.target(path.kin, q, []) if callable(st.target) else st.target
        rotation = st.rotation(path.kin, q, []) if callable(st.rotation) else st.rotation
        q = _follow(path, q, opening, np.asarray(target, float), np.asarray(rotation, float))
        if q is None:
            return False
    return True


def plan_lay_flat(kin, q, part, fixture, obstacles=()) -> tuple[list, np.ndarray]:
    """Pick a leaning or standing bolt and lay it flat on a clear table spot. Returns (stages, spot xy).

    `part` is a PartEstimate with `pose` and (leaning) `head_xyz`/`tip_xyz` (bolt_strategies.with_pose).
    Raises ValueError to decline (unknown pose, no drawing, no clear spot)."""
    pose = getattr(part, "pose", None)
    q = np.asarray(q, float)
    if pose == bs.LEANING:
        grasp = bs.leaning_grasp(kin, q, part)
    elif pose == bs.STANDING:
        seen = getattr(part, "seen_from", None)
        grasp = bs.standing_grasp(kin, q, part, bs.RIGHT_CAMERA_XY if seen is None else seen)
    else:
        raise ValueError(f"lay-flat is for leaning or standing bolts, not {pose}")
    cands = spots(grasp["drawing"], fixture, obstacles, grasp["point"][:2])
    if not cands:
        raise ValueError("no clear table spot to lay the bolt down")
    path = _Path(kin)
    low = grasp["approach_z"]
    for approach_z in sorted({low, max(low, APPROACH_ZS[0]), max(low, APPROACH_ZS[1])}):
        # Straight from the look pose to Keanu's low hover can bend the elbow into its J3 range for a bolt
        # leaning near the base (stand_16: the approach stalled at J3 -152 deg): hover higher, descend further.
        grasp["approach_z"] = approach_z
        pick = bs.pick_stages(grasp)
        lifted = q
        for st in pick:      # where the lift ends, by the runner's IK (None: no safe way found)
            lifted = _follow(path, lifted, 1.0 if st.gripper > .5 else HELD_OPENING, st.target, st.rotation)
            if lifted is None:
                break
        if lifted is not None:
            break
    if lifted is None:   # no hover height checks out: keep Keanu's own (proven on the tray tasks)
        grasp["approach_z"] = low
        pick = bs.pick_stages(grasp)
    for _, mid, line in cands[:MAX_CHECKED] if lifted is not None else cands[:1]:
        place = bs.place_stages(grasp, np.r_[mid, 0.0], line, feel=False)
        moves = [st for st in place if st.name.startswith("turn-") or st.name in ("carry", "lower")]
        if lifted is None or _feasible(path, lifted, moves, HELD_OPENING):
            place[-1].limit = WAIT_STEPS
            return pick + place, mid
    raise ValueError("no clear table spot the bolt can be laid down on safely")
