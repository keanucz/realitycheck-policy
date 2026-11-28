# Copied unchanged from keanu/insertion-skill@ce57993 experiments/insertion/insert_plan.py (keanucodex's camera-only
# bolt insertion as a plan for the rc_v1 runner). Keep in sync with that branch.
"""Bolt insertion for rc_v1's unmodified Mover.

Load this whole plan for the hole goal, before the generic pick stages.
Use rc_v1's calibrated bolt and bore estimates and its usual
Mover.after_lift = bolt_strategies.holding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .strategy import BOX_BODIES, BOX_HI, BOX_LO, J1_RANGE, J3_RANGE, Stage

UP = np.array([0., 0., 1.])
CLOSING = np.array([0., 1., 0.])
TURN_HEADINGS = (0, 20, -20, 40, -40, 65, -65, 90, -90, 120, -120, 150, -150, 180)
TURN_WAYPOINTS = 12


@dataclass(frozen=True)
class _Bolt:
    length: float
    head_height: float
    across_flats: float
    diameter: float
    grasp_offset: float
    grasp_z: float
    held_opening: float
    depth: float
    release_opening: float


_BOLTS = {
    "bolt_m16x50": _Bolt(.050, .010, .024, .016, .014, .037, .20, .012, .55),
    "bolt_m24x70": _Bolt(.070, .015, .036, .024, .021, .040, .22, .018, .65),
    "bolt_m30x100": _Bolt(.100, .0187, .046, .030, .030, .043, .26, .020, .72),
}


def _unit(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("bolt insertion needs a resolved axis")
    return vector / norm


def _frame(first, second):
    first = _unit(first)
    second = _unit(second - first * (first @ second))
    return np.column_stack((first, second, np.cross(first, second)))


def _rotate(axis, angle):
    x, y, z = axis
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + np.sin(angle) * cross + (1. - np.cos(angle)) * (cross @ cross)


def _endpoints(part, bolt):
    if part.head_xyz is not None and part.tip_xyz is not None:
        return np.asarray(part.head_xyz, float), np.asarray(part.tip_xyz, float)
    if part.pose in ("standing", "leaning") or not part.head_known:
        raise ValueError("bolt insertion needs calibrated head_xyz and tip_xyz for this pose")
    dip = np.arctan2(.5 * (bolt.across_flats - bolt.diameter), bolt.length)
    head_z = .5 * (bolt.across_flats * np.cos(dip) + bolt.head_height * np.sin(dip))
    tip_z = .5 * bolt.diameter * np.cos(dip)
    if part.camera is not None and part.head_px is not None and part.tip_px is not None:
        head = part.camera.to_plane(part.head_px, head_z)
        tip = part.camera.to_plane(part.tip_px, tip_z)
        if head is not None and tip is not None:
            return np.asarray(head, float), np.asarray(tip, float)
    axis_xy = _unit(np.asarray(part.axis_xy, float))
    # The projection of the mask centroid sits near the middle of the visible bolt.
    head = np.r_[np.asarray(part.xy, float) + .5 * bolt.length * axis_xy, head_z]
    tip = np.r_[np.asarray(part.xy, float) - .5 * (bolt.length + bolt.head_height) * axis_xy, tip_z]
    return head, tip


class _Path:
    """Work in the runner's tighter envelope and preserve its bent-elbow branch."""

    def __init__(self, kin):
        self.kin = kin
        self.box = [kin.model.body(name).id for name in BOX_BODIES]
        self.arm = np.isin(kin.model.geom_bodyid, self.box)

    def safe(self, q):
        if not (J1_RANGE[0] + .02 < q[0] < J1_RANGE[1] - .02
                and J3_RANGE[0] + .02 < q[2] < J3_RANGE[1] - .02
                and np.max(np.abs(q)) < 6.24):
            return False
        kin = self.kin
        kin.set_joints(q)
        positions = kin.data.xpos[self.box]
        if np.any(positions < BOX_LO + .004) or np.any(positions > BOX_HI - .004):
            return False
        return not any(self.arm[int(c.geom1)] and self.arm[int(c.geom2)] for c in kin.data.contact)

    def solve(self, q, opening, point, rotation):
        kin = self.kin
        q = q.copy()
        for _ in range(120):
            delta, distance, turn = kin.step_towards(q, opening, point, rotation)
            if distance < .00025 and turn < .002 and np.trace(kin.rotation().T @ rotation) > 2.99:
                return q if self.safe(q) else None
            q += delta
            if not np.isfinite(q).all() or np.max(np.abs(q)) > 7.:
                return None
        return None

    def segment(self, start, end, opening, min_height):
        for q in np.linspace(start, end, 19):
            if not self.safe(q) or self.kin.grip_point(opening)[2] < min_height:
                return False
        return True

    def pose(self, q, opening):
        self.kin.set_joints(q)
        return self.kin.grip_point(opening), self.kin.rotation()

    def upright(self, q, opening, tip_tool, axis_tool, seat, height, depth):
        local = _frame(axis_tool, CLOSING)
        radial = _unit(np.r_[seat[:2], 0.])
        trials = []
        for degrees in TURN_HEADINGS:
            heading = _rotate(UP, np.deg2rad(degrees)) @ radial
            for sign in (1., -1.):
                rotation = _frame(UP, sign * np.cross(heading, UP)) @ local.T
                centre = seat - rotation @ tip_tool
                hover = centre.copy()
                hover[2] = max(height, centre[2] + .046)
                end = self.solve(q, opening, hover, rotation)
                if end is None or not self.segment(q, end, opening, .185):
                    continue
                insert = self.solve(end, opening, centre - depth * UP, rotation)
                if insert is None or not self.segment(end, insert, opening, seat[2] + .012):
                    continue
                span = end - q
                cost = np.max(np.abs(span)) + .35 * np.linalg.norm(span) + .004 * abs(degrees)
                trials.append((cost, end, rotation))
        return min(trials, key=lambda trial: trial[0])[1:] if trials else None


def plan_insert_bolt(kin, q, part, seat, fixture) -> list[Stage]:
    """Return a whole pick, turn, insert and retreat plan for a lying or leaning bolt.

    Use calibrated world head_xyz and tip_xyz when available, especially
    for a leaning start. For a lying start the calibrated image endpoints
    or xy and directed axis_xy also work. The seat is the world XYZ at the
    bore mouth. An optional part.measure_held(kin, q) callback can use the
    current camera frame at "held-look" and return world (head_xyz, tip_xyz)
    or None when the view is inconclusive.
    """
    bolt = _BOLTS.get(part.part_id)
    if bolt is None:
        raise ValueError(f"unsupported bolt: {part.part_id}")
    if part.pose == "standing":
        raise ValueError("standing insertion requires tipping and reacquiring the bolt")
    seat = np.asarray(seat, float)
    head, tip = _endpoints(part, bolt)
    axis = _unit(head - tip)
    leaning = part.pose == "leaning"
    along = _unit(np.r_[-axis[:2], 0.])
    kin.set_joints(q)
    down = np.array([0., 0., -1.])
    closing = np.cross(along, UP)
    if closing @ kin.rotation()[:, 1] < 0:
        closing = -closing
    rotation = np.column_stack((np.cross(closing, down), closing, down))
    point = head - (.5 * bolt.head_height + bolt.grasp_offset) * axis
    height = .25
    opening = bolt.held_opening
    depth = bolt.depth
    pad_size = kin.model.geom_size[kin.pads[0]][[0, 2, 1]]
    if leaning:
        fraction = .32 if bolt.length <= .05 else .50
        height = .27
        opening = .145 if bolt.length <= .05 else opening
        depth = .006 if bolt.length <= .05 else depth
        point = head - fraction * (bolt.length + .5 * bolt.head_height) * axis - .010 * along
        tilt = np.copysign(np.deg2rad(55.), rotation[:, 0] @ along)
        rotation = _rotate(closing, tilt) @ rotation
        point[2] = max(point[2], np.abs(rotation[2]) @ pad_size + .004)
        outward = np.array([np.cos(fixture[2]), np.sin(fixture[2])])
        gap = (point[:2] - np.asarray(fixture[:2])) @ outward - .125
        extent = np.abs(outward @ rotation[:2]) @ pad_size
        point[:2] += max(0., extent + .006 - gap) * outward
    else:
        point[2] = bolt.grasp_z
    hover = point.copy()
    hover[2] = max(point[2] + .10, tip[2] + .075)
    if leaning:
        hover[:2] -= .055 * rotation[:2, 2]
    lift = np.r_[point[:2], height]
    path = _Path(kin)
    state = {}

    # The tilted pickup reaches its hover via short FK waypoints. The planned
    # Cartesian targets reproduce a checked joint path in the runner's IK.
    stages = []
    if leaning:
        above = path.solve(np.asarray(q, float), 1., hover, rotation)
        if above is None or not path.segment(q, above, 1., .120):
            raise ValueError("no safe leaning grasp approach")
        for i, waypoint in enumerate(np.linspace(q, above, 9)[1:], 1):
            target, rot = path.pose(waypoint, 1.)
            stages.append(Stage(f"approach-{i}", target, rot, 1., 65, "reached"))
    else:
        stages.append(Stage("approach", hover, rotation, 1., 150, "reached"))
    stages.extend([
        Stage("descend", point, rotation, 1., 100, "reached"),
        Stage("pinch-height", point, rotation, 1., 12, "count"),
        Stage("close", point, rotation, 0., 25, "count"),
        Stage("lift", lift, rotation, 0., 105, "reached"),
    ])

    def transfer_target(kin, actual_q, log):
        # Mover logs the observed pad centre but excludes the measured opening.
        # The grasp transform uses the predicted shank opening for this size.
        realised_grip = np.asarray(log[-2]["grip_point"], float)
        tip_tool = rotation.T @ (tip - realised_grip)
        tip_tool[2] -= .35 * bolt.diameter
        state["tip"] = tip_tool
        state["axis"] = rotation.T @ axis
        here, _ = path.pose(actual_q, opening)
        if path.upright(actual_q, opening, tip_tool, state["axis"], seat, height, depth) is not None:
            return here
        for xy_offset in ((.04, -.12), (-.06, -.11), (.04, .12)):
            waypoint = np.r_[seat[:2] + xy_offset, height]
            transfer_q = path.solve(actual_q, opening, waypoint, rotation)
            if transfer_q is None or not path.segment(actual_q, transfer_q, opening, .185):
                continue
            if path.upright(transfer_q, opening, tip_tool, state["axis"], seat, height, depth) is not None:
                return waypoint
        raise ValueError("no safe upright transfer after lift")

    stages.append(Stage("transfer", transfer_target, rotation, 0., 120, "reached"))

    def turn_point(kin, actual_q, log, index):
        if index == 0:
            turn = path.upright(actual_q, opening, state["tip"], state["axis"], seat, height, depth)
            if turn is None:
                raise ValueError("no safe upright transfer from measured joints")
            end, state["rotation"] = turn
            state["waypoints"] = [
                path.pose(candidate, opening)
                for candidate in np.linspace(actual_q, end, TURN_WAYPOINTS + 1)[1:]
            ]
        return state["waypoints"][index][0]

    for i in range(TURN_WAYPOINTS):
        stages.append(Stage(f"turn-{i + 1}",
                            lambda kin, q, log, i=i: turn_point(kin, q, log, i),
                            lambda kin, q, log, i=i: state["waypoints"][i][1], 0., 55, "reached"))

    def line_up(kin, actual_q, log):
        grip, cursor = path.pose(actual_q, opening)
        refined = getattr(part, "measure_held", None)
        if refined is not None and (estimate := refined(kin, actual_q)) is not None:
            held_head, held_tip = np.asarray(estimate, float)
            state["tip"] = cursor.T @ (held_tip - grip)
            state["axis"] = cursor.T @ _unit(held_head - held_tip)
        rot = state["rotation"]
        measured_axis = rot @ state["axis"]
        up_axis = np.cross(measured_axis, UP)
        sine = np.linalg.norm(up_axis)
        if 1e-6 < sine < .25 and measured_axis[2] > 0:
            rot = _rotate(up_axis / sine, np.arctan2(sine, measured_axis[2])) @ rot
        state["rotation"] = rot
        state["centre"] = seat - rot @ state["tip"]
        clearance = state["centre"][2] - seat[2] - np.abs(rot[2]) @ pad_size - .006
        state["depth"] = min(depth, clearance)
        if state["depth"] < .003:
            raise ValueError("grasp leaves insufficient clearance above the bore")
        return state["centre"] + .030 * UP

    def final_target(dz):
        return lambda kin, q, log: state["centre"] + dz * UP

    def final_rotation(kin, q, log):
        return state["rotation"]

    def insert_target(kin, q, log):
        return state["centre"] - state["depth"] * UP

    def release_target(kin, q, log):
        kin.set_joints(q)
        return kin.grip_point(opening)

    def clear_fingers(kin, q, log):
        here, rot = path.pose(q, bolt.release_opening)
        for back in (.032, .020, .010, 0.):
            clear = here - back * rot[:, 2] + (.016 + .4 * (.032 - back)) * UP
            end = path.solve(q, bolt.release_opening, clear, rot)
            if end is not None and path.segment(q, end, bolt.release_opening, seat[2]):
                return clear
        return here + .025 * UP

    def retreat(kin, q, log):
        kin.set_joints(q)
        return kin.grip_point(bolt.release_opening) + .080 * UP

    stages.extend([
        Stage("held-look", line_up, final_rotation, 0., 90, "reached"),
        Stage("bore-approach", final_target(.007), final_rotation, 0., 80, "reached"),
        Stage("bore-align", final_target(.007), final_rotation, 0., 12, "count"),
        Stage("insert", insert_target, final_rotation, 0., 60, "reached"),
        Stage("insert-settle", insert_target, final_rotation, 0., 13, "count"),
        Stage("release", release_target, final_rotation, bolt.release_opening, 25, "count"),
        Stage("clear-fingers", clear_fingers, final_rotation, bolt.release_opening, 70, "reached"),
        Stage("retreat", retreat, final_rotation, bolt.release_opening, 85, "reached"),
        Stage("settle", lambda kin, q, log: kin.grip_point(bolt.release_opening),
              final_rotation, bolt.release_opening, 12, "count"),
    ])
    return stages
