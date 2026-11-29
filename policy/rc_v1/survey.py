"""Survey, then act: before a grasp (and later a place) the exact wrist camera takes a close oblique look.

Every big gain so far came from last-moment perception with the wrist camera, whose pose forward kinematics
gives exactly (the side cameras stay ~5 mm right / ~16 mm left off at the parts even after calibration).
This module holds the pieces that do not depend on the policy's phases:

  * survey_pose(): a reachable wrist pose whose camera looks at a point from range `distance`, tilted
    `tilt` beyond the camera's own mount angle (oblique: straight overhead at 0.16 m foreshortens a leaning
    bolt into a lying one). Candidates are checked by simulating the Mover's IK steps with its J1/J3 clips
    and the safety box; the Mover still runs the motion and its _safe checks stay in charge.
  * the estimator hook: PART_ESTIMATORS[shape] and SEAT_ESTIMATORS[kind] are lists of callables
        est(part_id, image, camera, joints, rough_target, fixture) -> SurveyEstimate | None
    tried in order (the first confident, plausible answer wins). `image` is the decoded RGB wrist frame
    (640x360), `camera` the exact geometry.Camera, `joints` the six measured joint angles (rad),
    `rough_target` the policy's current PartEstimate (parts) or world xyz (seats), `fixture` (x, y, yaw).
    An estimator that is only valid from one pose (e.g. jooncodex's nut models, trained at a fixed overhead
    survey pose) sets the attribute `required_pose = (joints6, tolerance_rad)`: the policy then moves the
    wrist there instead of the oblique pose. An estimator abstains by returning None.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .strategy import BOX_BODIES, BOX_HI, BOX_LO, J1_RANGE, J3_RANGE, REACHED, TURNED

SURVEY_DISTANCE = 0.42      # metres from the wrist camera to the surveyed point (fit is 1.4 mm median at ~0.45)
SURVEY_TILT = math.radians(12)   # beyond the camera's own ~23 deg mount: ~35 deg off vertical in all
SURVEY_MIN_Z = 0.20         # grip point never lower than this during a survey (fixture block top is 0.115)
SURVEY_GATE = 0.06          # metres: a survey estimate further than this from the rough one is another part
SURVEY_SIM_STEPS = 160      # IK steps simulated per candidate pose
SURVEY_BOX_MARGIN = 0.04    # metres inside the Mover's own box margin: the real arm lags and overshoots


@dataclass
class SurveyEstimate:
    """What an estimator saw. `part` (a perception.PartEstimate) is optional: when given, it replaces the
    policy's target as is (it carries pixels, camera and 3D head/tip); otherwise the fields below are merged
    into a copy of the rough target."""
    part_id: str
    xy: np.ndarray
    yaw: float | None = None          # bolts: world axis angle (tip -> head); nuts: a flat normal (mod 60 deg)
    rest_pose: str | None = None      # "lying" | "standing" | "leaning" | "flat" | "on_edge"
    seat_xy: np.ndarray | None = None
    seat_yaw: float | None = None
    confidence: float = 0.0
    residual: float | None = None
    source: str = ""
    part: object = None
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------------------ survey pose
def _rodrigues(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def _down(yaw):
    """Tool pointing straight down, its x axis at world yaw `yaw`."""
    x = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack((x, np.cross(z, x), z))


def simulate(kin, q, target, rot, opening=1.0, steps=SURVEY_SIM_STEPS):
    """The Mover's IK steps towards (target, rot) with its J1/J3 clips and the safety box; (ok, steps, q)."""
    q = np.asarray(q, float).copy()
    box_ids = [kin.model.body(n).id for n in BOX_BODIES]
    for i in range(steps):
        dq, dist, turn = kin.step_towards(q, opening, target, rot)
        if dist < REACHED and turn < TURNED:
            return True, i, q
        nxt = q + dq
        nxt[0] = np.clip(nxt[0], *J1_RANGE)
        nxt[2] = np.clip(nxt[2], *J3_RANGE)
        kin.set_joints(nxt)
        pos = kin.data.xpos[box_ids]
        if not (np.all(pos >= BOX_LO + SURVEY_BOX_MARGIN) and np.all(pos <= BOX_HI - SURVEY_BOX_MARGIN)):
            return False, i, q
        q = nxt
    return False, steps, q


def survey_pose(kin, q, point, opening=1.0, distance=SURVEY_DISTANCE, tilt=SURVEY_TILT, min_z=SURVEY_MIN_Z):
    """(grip-point target, tool rotation, simulated steps) for a wrist look at world `point`, or None.

    The camera is rigid on the tool: from the current pose get its offset and view direction in the tool
    frame, then for each candidate tool rotation (tool down at the home look pose's yaw, tilted so the camera
    looks more obliquely) put the camera `distance` back along its view ray from `point`. Candidates go from
    the requested tilt and range to milder ones; the first the simulated IK reaches without leaving J1/J3 or
    the box (with a margin) wins. Only the home yaw: a survey turned 90 deg left the wrist unable to turn back
    to the home pose within 220 steps (bolt_and_nut_to_fixture 901), and at 180 deg the IK's rotation error
    vanishes. None: no survey here (the caller acts on the estimate it has)."""
    from .geometry import CELL
    point = np.asarray(point, float)
    kin.set_joints(np.asarray(CELL["home_q"], float))
    home_rot = kin.rotation()
    kin.set_joints(q)
    r0 = kin.rotation()
    grip0 = kin.grip_point(opening)
    cam = kin.wrist_camera()
    c_local = r0.T @ (cam.pos - grip0)
    v_local = r0.T @ (-cam.rot[:, 2])             # the camera looks along its -z
    base = _down(math.atan2(home_rot[1, 0], home_rot[0, 0]))
    v = base @ v_local
    h = np.array([v[0], v[1], 0.0])
    side = np.cross(np.array([0.0, 0.0, 1.0]), h / max(np.linalg.norm(h), 1e-9))
    best = None
    for t, d in ((tilt, distance), (0.5 * tilt, distance), (0.0, distance), (0.0, 0.36)):
        rot = base
        if t > 0:
            for sign in (1.0, -1.0):
                cand = _rodrigues(side, sign * t) @ base
                v2 = cand @ v_local
                if math.atan2(np.linalg.norm(v2[:2]), -v2[2]) > math.atan2(np.linalg.norm(v[:2]), -v[2]):
                    rot = cand                     # this sign looks more obliquely
                    break
        cam_pos = point - d * (rot @ v_local)
        grip = cam_pos - rot @ c_local
        if grip[2] < min_z:
            grip = grip + np.array([0.0, 0.0, min_z - grip[2]])
        ok, n, _ = simulate(kin, q, grip, rot, opening)
        if ok:
            best = (grip, rot, n)
            break
    kin.set_joints(q)
    return best


# ------------------------------------------------------------------ default part estimator
def _shape(part_id: str) -> str:
    return part_id.split("_")[0]


class WristPartEstimator:
    """Classical silhouette fit in the wrist view (full pose: xy at the part's true height, bolts with pose
    and 3D head/tip) plus the network's wrist detections. Keeps the rough target's size class unless the
    classical fit and the network both see the other size there (no size rule goal changes size)."""

    def __init__(self, perc, deadline_fn=None, allow_resize=True):
        self.perc = perc
        self.deadline_fn = deadline_fn or (lambda: None)
        self.allow_resize = allow_resize

    def __call__(self, part_id, image, camera, joints, rough, fixture):
        from .policy import KIT_TARGETS
        shape = _shape(part_id)
        near = np.asarray(rough.xy, float)
        views, cams = {"wrist": image}, {"wrist": camera}
        try:
            classical = [c for c in self.perc.classical_parts(views, cams, fixture, order=("wrist",),
                                                              deadline=self.deadline_fn())
                         if _shape(c.part_id) == shape and not c.truncated
                         and np.linalg.norm(c.xy - near) <= SURVEY_GATE]
        except Exception:
            classical = []
        network = []
        for pid in KIT_TARGETS.get(shape, (part_id,)):
            try:
                network += [e for e in self.perc.find_all(pid, views, cams, order=("wrist",))
                            if np.linalg.norm(e.xy - near) <= SURVEY_GATE]
            except Exception:
                pass

        def nearest(cands):
            return min(cands, key=lambda e: np.linalg.norm(e.xy - near)) if cands else None

        same_c = nearest([c for c in classical if c.part_id == part_id])
        other_c = nearest([c for c in classical if c.part_id != part_id])
        pick, why = None, ""
        if self.allow_resize and other_c is not None and (same_c is None or
                np.linalg.norm(other_c.xy - near) < np.linalg.norm(same_c.xy - near) - 0.01):
            agree = [e for e in network if e.part_id == other_c.part_id and np.linalg.norm(e.xy - other_c.xy) <= 0.03]
            if agree and other_c.conf >= 0.5:
                pick, why = other_c, "classical+network resize"
        if pick is None and same_c is not None:
            pick, why = same_c, "classical"
        if pick is None:
            same_n = nearest([e for e in network if e.part_id == part_id])
            if same_n is not None and same_n.conf >= 0.5:
                pick, why = same_n, "network"
        if pick is None:
            return None
        yaw = None
        if shape == "bolt" and pick.head_known:
            yaw = float(math.atan2(pick.axis_xy[1], pick.axis_xy[0]))
        elif shape == "nut" and pick.flat_yaw is not None:
            yaw = float(pick.flat_yaw)
        return SurveyEstimate(pick.part_id, np.asarray(pick.xy, float), yaw, pick.pose, confidence=float(pick.conf),
                              source=why, part=pick)


# Optional side-camera orientation check: f(policy, episode_state, views, cams) -> PartEstimate | None, the
# target as a side camera sees it whole (pose, head/tip). None: the policy's own right-then-left classical fit.
ORIENTATION_CHECK = None

PART_ESTIMATORS: dict[str, list] = {"bolt": [], "nut": [], "washer": []}
SEAT_ESTIMATORS: dict[str, list] = {"bore": [], "pocket": [], "tray": [], "bolt": []}


def register_part_estimator(shape: str, est, first: bool = True) -> None:
    """Plug in another estimator for a part shape ("bolt" | "nut" | "washer"); `first` tries it before the
    default classical+network one."""
    lst = PART_ESTIMATORS.setdefault(shape, [])
    lst.insert(0, est) if first else lst.append(est)


def register_seat_estimator(kind: str, est, first: bool = True) -> None:
    lst = SEAT_ESTIMATORS.setdefault(kind, [])
    lst.insert(0, est) if first else lst.append(est)


class FixtureSeatEstimator:
    """keanucodex's fixture silhouette fit (fixture_refine.FixtureRefiner) on the close survey view: the whole
    block is in view at the survey range, so the fit gives the fixture pose and with it every seat."""

    def __init__(self, refiner):
        self.refiner = refiner

    def __call__(self, seat_name, image, camera, joints, rough_seat, fixture):
        from .geometry import fixture_to_world, keypoint_local3
        if fixture is None:
            return None
        new = self.refiner.fit_pose(image, camera, fixture)
        if new is None or np.allclose(np.asarray(new, float), np.asarray(fixture, float)):
            return None
        xy = np.asarray(fixture_to_world(keypoint_local3(seat_name), *new), float)[:2]
        return SurveyEstimate(seat_name, xy, seat_xy=xy, seat_yaw=float(new[2]), confidence=1.0,
                              source="fixture silhouette", extra={"fixture": tuple(new)})


def run_seat_estimators(kind, seat_name, image, camera, joints, rough_seat, fixture, notes=None):
    """First answer from the seat estimators of this kind ("bore" | "pocket" | "tray" | "bolt")."""
    for est in SEAT_ESTIMATORS.get(kind, []):
        rp = getattr(est, "required_pose", None)
        if rp is not None and np.max(np.abs(np.asarray(joints, float) - np.asarray(rp[0], float))) > rp[1]:
            continue
        try:
            out = est(seat_name, image, camera, joints, rough_seat, fixture)
        except Exception as exc:
            if notes is not None:
                notes.append(f"seat estimator {type(est).__name__} failed ({type(exc).__name__})")
            continue
        if out is not None:
            return out
    return None


def required_pose(shape: str):
    """The joints an estimator for `shape` insists on (the first one that sets required_pose), else None."""
    for est in PART_ESTIMATORS.get(shape, []):
        rp = getattr(est, "required_pose", None)
        if rp is not None:
            return rp
    return None


def run_part_estimators(part_id, image, camera, joints, rough, fixture, notes=None):
    """First confident, plausible estimate from the estimators registered for this part's shape."""
    for est in PART_ESTIMATORS.get(_shape(part_id), []):
        rp = getattr(est, "required_pose", None)
        if rp is not None and np.max(np.abs(np.asarray(joints, float) - np.asarray(rp[0], float))) > rp[1]:
            continue                               # not at the pose it was trained for
        try:
            out = est(part_id, image, camera, joints, rough, fixture)
        except Exception as exc:                   # a plug-in must never cost the goal
            if notes is not None:
                notes.append(f"survey estimator {getattr(est, '__name__', type(est).__name__)} failed ({type(exc).__name__})")
            continue
        if out is None or _shape(out.part_id) != _shape(part_id):
            continue
        if np.linalg.norm(np.asarray(out.xy, float) - np.asarray(rough.xy, float)) > SURVEY_GATE:
            continue
        return out
    return None


def apply_estimate(rough, est: SurveyEstimate):
    """The policy's new target: the estimator's own PartEstimate, else a copy of `rough` with its fields."""
    if est.part is not None:
        part = est.part
        if getattr(rough, "head_known", False) and not part.head_known and part.axis_xy is not None:
            part.axis_xy = rough.axis_xy if part.axis_xy @ rough.axis_xy >= 0 else -part.axis_xy
            part.head_known = True
        if _shape(part.part_id) == "nut" and part.flat_yaw is None:
            part.flat_yaw = rough.flat_yaw
        return part
    import copy
    part = copy.copy(rough)
    part.part_id, part.xy = est.part_id, np.asarray(est.xy, float)
    if est.rest_pose is not None:
        part.pose = est.rest_pose
    if est.yaw is not None:
        if _shape(est.part_id) == "nut":
            part.flat_yaw = float(est.yaw)
        elif _shape(est.part_id) == "bolt":
            part.axis_xy, part.head_known = np.array([math.cos(est.yaw), math.sin(est.yaw)]), True
    part.source = "wrist"
    return part
