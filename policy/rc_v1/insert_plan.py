# The legacy insertion plan came from keanu/insertion-skill@ce57993.
# The large-bolt plan uses the same rc_v1 runner.
"""Bolt insertion for rc_v1's unmodified Mover.

Load this whole plan for the hole goal, before the generic pick stages.
Use rc_v1's calibrated bolt and bore estimates and its usual
Mover.after_lift = bolt_strategies.holding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import BASE_Z, CELL, fixture_to_world, keypoint_local3
from .strategy import BOX_BODIES, BOX_HI, BOX_LO, J1_RANGE, J3_RANGE, Stage

UP = np.array([0., 0., 1.])
CLOSING = np.array([0., 1., 0.])
TURN_HEADINGS = (0, 20, -20, 40, -40, 65, -65, 90, -90, 120, -120, 150, -150, 180)
TURN_WAYPOINTS = 12
SEAT_CAGE = .045          # opening added to the held one: frees the shank, the head still cannot pass the pads
SEAT_CAGE_STEPS = 8
SEAT_SEARCH = .0025       # cross search at the bore mouth, metres each way
SEAT_SEARCH_STEPS = 4
SEAT_PROBE = .003         # gripped cross search when a large bolt's descent stalls above its depth
TAP_HOVER = .030          # closed pads start this far above a seated head
TAP_STEP = .006           # and come down this far per stage
TAP_STEPS = 3
TAP_BLOCKED = 2           # stages without progress before the tap gives up (bounds the push)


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


def _seat_stages(opening, rotation, caging, searching):
    """Final seating shared by both plans, between the gripped insertion and the release.

    Only where `caging(log)` is true (the descent stalled above its depth, or a leaning pick): the pads open a
    few millimetres into a cage, so a shank the grip held cocked or shallow hangs free, lines up on the bore
    and slides down until its head rests on the pads, and the release only drops it the last bit. Where
    `searching(log)` is also true the cage walks a small cross so a tip resting on the chamfer or the rim
    finds the hole. Nothing here pushes down: the hand stays at the height the insertion reached. A clean
    insertion spends no steps here.
    """
    cage = min(opening + SEAT_CAGE, 1.)
    anchor = {}

    def hold(kin, q, log):
        if "xyz" not in anchor:
            kin.set_joints(q)
            anchor["xyz"] = kin.grip_point(cage)      # the hand stays where the insertion left it
            anchor["cage"] = bool(caging(log))
            if not anchor["cage"]:
                stages[0].limit = 0
        return anchor["xyz"]

    stages = [Stage("seat-cage", hold, rotation, cage, SEAT_CAGE_STEPS, "count")]
    offsets = [(1., 0.), (-1., 0.), (0., 1.), (0., -1.), (0., 0.)]

    def search(index):
        def target(kin, q, log):
            if index == 0:
                anchor["search"] = anchor["cage"] and bool(searching(log))
            if not anchor["search"]:
                stages[1 + index].limit = 0            # nothing stalled: skip the search at no cost in steps
            return hold(kin, q, log) + SEAT_SEARCH * np.r_[offsets[index], 0.]
        return target

    stages += [Stage(f"seat-search-{i + 1}", search(i), rotation, cage, SEAT_SEARCH_STEPS, "count")
               for i in range(len(offsets))]
    return stages


def _head_sink(bolt, raised):
    """How far the hex head sinks into the bore's chamfer (none on a washer)."""
    if raised:
        return 0.
    dims = CELL["seats_nominal_world"]["bore_m16" if bolt.length <= .05 else "bore_m24" if bolt.length < .08 else "bore_m30"]
    return float(np.clip(.5 * dims["diameter"] + dims["chamfer"] - bolt.across_flats / np.sqrt(3.), 0., dims["chamfer"]))


def _tap_stages(seat, head_top, pad_size, release_opening, tapping):
    """After the release and the finger clearance: closed pads come down on the head, on the bore's axis.

    They stop 1 mm above where a seated head's top is, so a seated bolt is not touched and a bolt left proud
    and cocked is pressed home. The descent is in short steps and gives up after TAP_BLOCKED stages without
    progress, which bounds the push. When `tapping()` is false every stage ends at once (no steps spent).
    """
    stages = []
    memo = {}

    def rise(kin, q, log):
        kin.set_joints(q)
        memo["low"] = head_top + np.abs(kin.rotation()[2]) @ pad_size + .001
        memo["blocked"] = 0
        if not tapping():
            for stage in stages:
                stage.limit = 0
        here = kin.grip_point(release_opening)
        return np.r_[here[:2], max(here[2], memo["low"] + TAP_HOVER)]

    def over(kin, q, log):
        return np.r_[seat[:2], memo["low"] + TAP_HOVER]

    def press(index):
        def target(kin, q, log):
            kin.set_joints(q)
            z = kin.grip_point(0.)[2]
            if index and memo["z"] - z < .001:
                memo["blocked"] += 1
            elif index:
                memo["blocked"] = 0
            memo["z"] = z
            if z <= memo["low"] + .0015 or memo["blocked"] >= TAP_BLOCKED:
                for stage in stages[2 + index:-1]:
                    stage.limit = 0                    # seated, or pushed long enough: go up
                return np.r_[seat[:2], z]
            return np.r_[seat[:2], max(memo["low"], z - TAP_STEP)]
        return target

    def up(kin, q, log):
        kin.set_joints(q)
        return kin.grip_point(0.) + .030 * UP

    def rotation(kin, q, log):
        kin.set_joints(q)
        return kin.rotation()

    stages += [Stage("tap-rise", rise, rotation, release_opening, 10, "count"),
               Stage("tap-over", over, rotation, 0., 20, "count")]
    stages += [Stage(f"tap-{i + 1}", press(i), rotation, 0., TAP_STEPS, "count") for i in range(8)]
    stages += [Stage("tap-up", up, rotation, 0., 6, "count")]
    return stages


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
    # A raised seat is the washer-stack skill; keep its existing pick and release.
    if bolt.length > .05 and float(seat[2]) <= CELL["block_top_z"] + .001:
        return _plan_large_bolt(kin, q, part, np.asarray(seat, float), fixture, bolt)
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
        cached = path.upright(actual_q, opening, tip_tool, state["axis"], seat, height, depth)
        if cached is not None:
            state["cached_turn"] = (actual_q.copy(), cached)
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
            ct = state.pop("cached_turn", None)
            turn = (ct[1] if ct is not None and np.max(np.abs(actual_q - ct[0])) < 2e-3
                    else path.upright(actual_q, opening, state["tip"], state["axis"], seat, height, depth))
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

    def settle_target(kin, q, log):
        # A stalled descent holds where it stopped instead of pressing on the rim for the settle.
        state["stalled"] = bool(log) and log[-1].get("end") != "reached"
        if state["stalled"]:
            kin.set_joints(q)
            return kin.grip_point(opening)
        return insert_target(kin, q, log)

    raised = float(seat[2]) > CELL["block_top_z"] + .001

    def searching(log=()):
        # The settle that ends well short of its target was blocked too (the descent itself ends within 4 mm).
        short = bool(log) and (log[-1].get("mm_to_go") or 0.) > 2.5
        state["stalled"] = state.get("stalled", False) or short
        return state["stalled"] or leaning

    def tapping():
        return state.get("stalled", False) or leaning or raised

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
        Stage("insert", insert_target, final_rotation, 0., 60, "reached", True),
        Stage("insert-settle", settle_target, final_rotation, 0., 13, "count"),
        *_seat_stages(opening, final_rotation, searching, searching),
        Stage("release", release_target, final_rotation, bolt.release_opening, 25, "count"),
        Stage("clear-fingers", clear_fingers, final_rotation, bolt.release_opening, 70, "reached"),
        *_tap_stages(seat, float(seat[2]) + bolt.head_height - _head_sink(bolt, raised), pad_size,
                     bolt.release_opening, tapping),
        Stage("retreat", retreat, final_rotation, bolt.release_opening, 85, "reached"),
        Stage("settle", lambda kin, q, log: kin.grip_point(bolt.release_opening),
              final_rotation, bolt.release_opening, 12, "count"),
    ])
    return stages


def _route_stages(path, point, rotation, opening, gripper, name, min_z, count=8, end=None):
    """Resolve a checked path from measured joints once, as short FK targets for Mover."""
    waypoints = []

    def point_at(q, i):
        if i == 0:
            target = end if end is not None else path.solve(q, opening, point, rotation)
            if target is None or not path.segment(q, target, opening, min_z):
                raise ValueError(f"no safe {name} path")
            waypoints[:] = [path.pose(joints, opening) for joints in np.linspace(q, target, count + 1)[1:]]
        return waypoints[i][0]

    return [Stage(f"{name}-{i + 1}", lambda kin, q, log, i=i: point_at(q, i),
                  lambda kin, q, log, i=i: waypoints[i][1], gripper, 65, "reached")
            for i in range(count)]


def _set_bolt_flat(path, q, head, tip, bolt, opening, fixture):
    """Pick a head-down bolt by the shank and set it near-flat before regrasping."""
    axis = _unit(head - tip)
    centre = head - .5 * bolt.length * axis
    down = -UP
    radial = _unit(np.r_[centre[:2], 0.])
    pick = tip + .027 * axis
    above = np.r_[pick[:2], .29]
    drop_xy = centre[:2] - .022 * radial[:2]
    lay_angle = np.deg2rad(21.)
    lay_z = .070 if bolt.length < .08 else .076
    lay_centre = np.r_[drop_xy, lay_z]
    clears_fixture = _fixture_wrist_check(path, fixture, CELL["block_top_z"])
    for degrees in (0., 25., -25., 45., -45., 60., -60., 80., -80., 100., -100.):
        lay = _rotate(UP, np.deg2rad(degrees)) @ radial
        for sign in (1., -1.):
            closing = sign * np.cross(lay, UP)
            pick_rot = np.column_stack((np.cross(closing, down), closing, down))
            approach = path.solve(q, 1., above, pick_rot)
            if approach is None or not path.segment(q, approach, 1., .16):
                continue
            low = path.solve(approach, 1., pick, pick_rot)
            lift = path.solve(approach, opening, above, pick_rot)
            if low is None or lift is None or not path.segment(approach, low, 1., .041):
                continue
            lowered_axis = np.cos(lay_angle) * lay - np.sin(lay_angle) * UP
            lay_rot = _frame(lowered_axis, closing) @ _frame(pick_rot.T @ axis, CLOSING).T
            centre_tool = pick_rot.T @ (centre - pick)
            centre_tool[2] -= .006
            lay_point = lay_centre - lay_rot @ centre_tool
            lay_hover = lay_point + .180 * UP
            turn = path.solve(lift, opening, lay_hover, lay_rot)
            if turn is None or not .23 < turn[4] < np.pi - .23 or not path.segment(lift, turn, opening, .15):
                continue
            lower = path.solve(turn, opening, lay_point, lay_rot)
            if (lower is None or not .21 < lower[4] < np.pi - .21
                    or not path.segment(turn, lower, opening, .030)
                    or not clears_fixture(turn, lower)):
                continue
            release = lay_point - .007 * lay_rot[:, 2]
            back = release - .055 * lay_rot[:, 2] + .135 * UP
            open_width = .58
            clear = path.solve(lower, open_width, back, lay_rot)
            if (clear is None or not path.segment(lower, clear, open_width, .024)
                    or not clears_fixture(lower, clear)):
                continue
            dip = np.arctan2(.5 * (bolt.across_flats - bolt.diameter), bolt.length)
            flat_axis = np.cos(dip) * lay + np.sin(dip) * UP
            # As the bearing end lands first, the shank settles back toward the wrist.
            flat_xy = drop_xy - (.016 if bolt.length < .08 else .020) * lay[:2]
            flat_centre = np.r_[flat_xy, .5 * bolt.diameter + .5 * bolt.length * np.sin(dip)]
            flat_head = flat_centre + .5 * bolt.length * flat_axis
            flat_tip = flat_centre - (.5 * bolt.length + .5 * bolt.head_height) * flat_axis

            clear_open = path.solve(clear, 1., back, lay_rot)
            if clear_open is None:
                continue
            _, at_clear = path.pose(clear_open, 1.)
            pinch_rot = _bolt_top_down(flat_axis, at_clear)
            near_head = flat_head - (.5 * bolt.head_height + _large_grasp_offset(bolt)) * flat_axis
            regrasp_hover = np.r_[near_head[:2], .215]
            regrasp = path.solve(clear_open, 1., regrasp_hover, pinch_rot)
            if regrasp is None or not path.segment(clear_open, regrasp, 1., .135):
                continue
            stages = _route_stages(path, above, pick_rot, 1., 1., "standing-approach", .16, end=approach)
            stages += [Stage("standing-descend", pick, pick_rot, 1., 110, "reached"),
                       Stage("standing-align", pick, pick_rot, 1., 10, "count"),
                       Stage("standing-close", pick, pick_rot, 0., 24, "count"),
                       Stage("lift", above, pick_rot, 0., 100, "reached")]
            stages += _route_stages(path, lay_hover, lay_rot, opening, 0., "lay-turn", .15, end=turn)
            stages += _route_stages(path, lay_point, lay_rot, opening, 0., "lay-lower", .028, count=6, end=lower)
            stages += [Stage("lay-settle", lay_point, lay_rot, 0., 10, "count"),
                       Stage("lay-release", release, lay_rot, open_width, 24, "count"),
                       Stage("lay-clear", back, lay_rot, open_width, 95, "reached"),
                       Stage("lay-wait", back, lay_rot, 1., 25, "count")]

            return stages, clear_open, flat_head, flat_tip, regrasp
    raise ValueError("no safe standing bolt set-down path")


def _fixture_wrist_check(path, fixture, top_z):
    """Return a conservative clearance test against the fixture's raised block."""
    kin = path.kin
    inverse_yaw = _rotate(UP, -fixture[2])
    origin = np.r_[fixture[:2], 0.]
    wrists = [kin.model.body(name).id for name in ("wrist_1_link", "wrist_2_link", "tool0", "gripper/base")]
    radius = np.array([.060, .060, .055, .055])
    block_low = np.array([-.026, -.115, 0.])
    block_high = np.array([.125, .115, top_z])

    def clears_fixture(start, end):
        for joints in np.linspace(start, end, 9):
            kin.set_joints(joints)
            xyz = (kin.data.xpos[wrists] + BASE_Z * UP - origin) @ inverse_yaw.T
            outside = np.maximum(np.maximum(block_low - xyz, xyz - block_high), 0.)
            if np.any(np.linalg.norm(outside, axis=1) < radius):
                return False
        return True

    return clears_fixture


def _large_bolt_turn(path, q, opening, tip_tool, axis_tool, seat, height, depth, fixture):
    """Search approach headings with clearance for the wrist and gripper behind the bolt."""
    local = _frame(axis_tool, CLOSING)
    radial = _unit(np.r_[seat[:2], 0.])
    clears_fixture = _fixture_wrist_check(path, fixture, seat[2])
    # Open fingers and their followers sweep backwards and across their closing axis.
    # Account for a seated nut during yaw choice, including at the bore's maximum stroke.
    occupied_pockets = []
    for size in (30, 36):
        pocket = f"hex_m{size}"
        xyz = fixture_to_world(keypoint_local3(pocket), *fixture)
        xyz[2] = CELL["seats_nominal_world"][pocket]["floor_z"] + .5 * CELL["parts"][f"nut_m{size}"]["thickness"]
        occupied_pockets.append(xyz)
    occupied_pockets = np.asarray(occupied_pockets)

    def finger_overlap(grip, rotation):
        xyz = (occupied_pockets - grip) @ rotation
        margins = np.column_stack((.030 - np.abs(xyz[:, 0]), .085 - np.abs(xyz[:, 1]),
                                   xyz[:, 2] + .117, .057 - xyz[:, 2]))
        return max(0., float(np.max(np.min(margins, axis=1))))

    trials = []
    for degrees in TURN_HEADINGS:
        heading = _rotate(UP, np.deg2rad(degrees)) @ radial
        for sign in (1., -1.):
            rotation = _frame(UP, sign * np.cross(heading, UP)) @ local.T
            approach = rotation[:, 2] @ radial
            centre = seat - rotation @ tip_tool
            hover = centre + .055 * UP
            hover[2] = max(hover[2], height)
            end = path.solve(q, opening, hover, rotation)
            if end is None or not path.segment(q, end, opening, .185):
                continue
            near = path.solve(end, opening, centre + .022 * UP, rotation)
            if near is None or not .22 < near[4] < np.pi - .22:
                continue
            insert = path.solve(near, opening, centre - depth * UP, rotation)
            if (insert is None or not .22 < insert[4] < np.pi - .22
                    or not path.segment(end, insert, opening, seat[2] + .012)
                    or not clears_fixture(end, insert)):
                continue
            span = end - q
            cost = np.max(np.abs(span)) + .35 * np.linalg.norm(span) - .70 * approach
            interference = finger_overlap(centre - depth * UP, rotation)
            trials.append((interference, cost, end, rotation))
    return min(trials, key=lambda trial: trial[:2])[2:] if trials else None


def _large_grasp_offset(bolt):
    return .016 if bolt.length < .08 else .018


def _bolt_top_down(axis, current):
    closing = _unit(np.cross(-axis, UP))
    if closing @ current[:, 1] < 0:
        closing = -closing
    return np.column_stack((np.cross(closing, -UP), closing, -UP))


def _return_after_m24(path, opening, fixture):
    """Return the sideways wrist to the runner's look posture on a checked joint path."""
    home = np.asarray(CELL["home_q"])
    clears_fixture = _fixture_wrist_check(path, fixture, CELL["block_top_z"])
    waypoints = []
    raise_count, return_count = 4, 10

    def target_at(q, index):
        if index == 0:
            here, rotation = path.pose(q, opening)
            # Rise before rolling the wrist toward home, leaving room over a seated part.
            for z in (.235, .270, .305):
                raised = path.solve(q, opening, np.r_[here[:2], max(z, here[2])], rotation)
                if (raised is None or not path.segment(q, raised, opening, .14)
                        or not path.segment(raised, home, opening, .195)
                        or not clears_fixture(q, raised) or not clears_fixture(raised, home)):
                    continue
                rise = np.linspace(q, raised, raise_count + 1)[1:]
                back = np.linspace(raised, home, return_count + 1)[1:]
                waypoints[:] = [path.pose(joints, opening) for joints in np.concatenate((rise, back))]
                break
            if not waypoints:
                waypoints[:] = [(here, rotation)] * (raise_count + return_count)
        return waypoints[index][0]

    return [Stage(f"return-look-{i + 1}", lambda kin, q, log, i=i: target_at(q, i),
                  lambda kin, q, log, i=i: waypoints[i][1], opening, 60, "reached")
            for i in range(raise_count + return_count)]


def _plan_large_bolt(kin, q, part, seat, fixture, bolt):
    """Near-head pinch, safe turn, guided deep insertion and back-out for M24/M30."""
    q = np.asarray(q, float)
    path = _Path(kin)
    head, tip = _endpoints(part, bolt)
    opening = .215 if bolt.length < .08 else .255
    prefix, regrasp = [], None
    if part.pose == "standing":
        prefix, q, head, tip, regrasp = _set_bolt_flat(path, q, head, tip, bolt, opening, fixture)
    axis = _unit(head - tip)
    along = _unit(np.r_[-axis[:2], 0.])
    leaning = part.pose == "leaning"
    height = .27
    pad = kin.model.geom_size[kin.pads[0]][[0, 2, 1]]
    bearing = head - .5 * bolt.head_height * axis
    offset = .016 if bolt.length < .08 else .018
    nominal = bearing - offset * axis
    kin.set_joints(q)
    current = kin.rotation()
    closing = np.cross(along, UP)
    if closing @ current[:, 1] < 0.:
        closing = -closing
    rotation = np.column_stack((np.cross(closing, -UP), closing, -UP))
    point = nominal.copy()
    if leaning:
        point = head - .50 * (bolt.length + .5 * bolt.head_height) * axis - .010 * along
        tilt = np.copysign(np.deg2rad(55.), rotation[:, 0] @ along)
        rotation = _rotate(closing, tilt) @ rotation
        point[2] = max(point[2], np.abs(rotation[2]) @ pad + .004)
        outward = np.array([np.cos(fixture[2]), np.sin(fixture[2])])
        gap = (point[:2] - np.asarray(fixture[:2])) @ outward - .125
        extent = np.abs(outward @ rotation[:2]) @ pad
        point[:2] += max(0., extent + .006 - gap) * outward
    else:
        point[2] = max(float(nominal[2]) + .020, .036)
    hover = point + .13 * UP
    if regrasp is not None:
        hover[2] = .215
    if leaning:
        hover[2] = max(hover[2], tip[2] + .075)
        hover[:2] -= .055 * rotation[:2, 2]
    lift = np.r_[point[:2], height]
    stages = prefix + _route_stages(path, hover, rotation, 1., 1., "approach", .12, end=regrasp)
    stages += [Stage("descend", point, rotation, 1., 100, "reached"),
               Stage("pinch-height", point, rotation, 1., 12, "count"),
               Stage("close", point, rotation, 0., 25, "count"),
               Stage("lift", lift, rotation, 0., 110, "reached")]

    dims = CELL["seats_nominal_world"]["bore_m24" if bolt.length < .08 else "bore_m30"]
    sink = np.clip(.5 * dims["diameter"] + dims["chamfer"] - bolt.across_flats / np.sqrt(3.),
                   0., dims["chamfer"])
    requested_depth = bolt.length + sink - .014
    state = {}

    def transfer_target(kin, actual_q, log):
        realised_grip = np.asarray(log[-2]["grip_point"], float)
        local_tip = rotation.T @ (tip - realised_grip)
        local_tip[2] -= .008 if leaning else .0075
        local_axis = rotation.T @ axis
        local_axis[2] += .008 if leaning else .003
        state["tip"], state["axis"] = local_tip, _unit(local_axis)
        # Size-dependent contact clearance, tested again at the selected rotation after the turn.
        depth = min(requested_depth, abs(local_tip[0]) - .023)
        state["depth"] = depth
        here, _ = path.pose(actual_q, opening)
        state["turn"] = _large_bolt_turn(path, actual_q, opening, local_tip, state["axis"],
                                         seat, height, depth, fixture)
        if state["turn"] is not None:
            return here
        for offset_xy in ((.04, -.12), (-.06, -.11), (.04, .12), (-.10, -.04)):
            waypoint = np.r_[seat[:2] + offset_xy, height]
            transfer = path.solve(actual_q, opening, waypoint, rotation)
            if transfer is None or not path.segment(actual_q, transfer, opening, .185):
                continue
            turn = _large_bolt_turn(path, transfer, opening, local_tip, state["axis"], seat, height, depth, fixture)
            if turn is not None:
                state["turn"] = turn
                return waypoint
        raise ValueError("no safe large-bolt transfer after lift")

    stages.append(Stage("transfer", transfer_target, rotation, 0., 120, "reached"))

    def turn_point(actual_q, i):
        if i == 0:
            end, state["rotation"] = state["turn"]
            if not path.segment(actual_q, end, opening, .185):
                raise ValueError("large-bolt turn left the checked path")
            state["waypoints"] = [path.pose(joints, opening)
                                  for joints in np.linspace(actual_q, end, TURN_WAYPOINTS + 1)[1:]]
        return state["waypoints"][i][0]

    stages += [Stage(f"turn-{i + 1}", lambda kin, q, log, i=i: turn_point(q, i),
                     lambda kin, q, log, i=i: state["waypoints"][i][1], 0., 55, "reached")
               for i in range(TURN_WAYPOINTS)]

    def line_up(kin, actual_q, log):
        grip, cursor = path.pose(actual_q, opening)
        refine = getattr(part, "measure_held", None)
        if refine is not None and (held := refine(kin, actual_q)) is not None:
            h, t = np.asarray(held, float)
            state["tip"], state["axis"] = cursor.T @ (t - grip), cursor.T @ _unit(h - t)
        rot = state["rotation"]
        estimated_axis = rot @ state["axis"]
        correction = np.cross(estimated_axis, UP)
        sine = np.linalg.norm(correction)
        if 1e-6 < sine < .25 and estimated_axis[2] > 0:
            rot = _rotate(correction / sine, np.arctan2(sine, estimated_axis[2])) @ rot
        state["rotation"] = rot
        state["mouth"] = seat - rot @ state["tip"]
        clearance = state["mouth"][2] - seat[2] - np.abs(rot[2]) @ pad - .007
        state["depth"] = min(requested_depth, clearance)
        if state["depth"] < .007:
            raise ValueError("large-bolt grasp leaves insufficient insertion clearance")
        return state["mouth"] + .022 * UP

    def final_rot(kin, q, log):
        return state["rotation"]

    def approach(kin, q, log):
        return state["mouth"] + .004 * UP

    probes = ((1., 0.), (-1., 0.), (0., 1.), (0., -1.))

    def lower(kin, q, log):
        state["insert_i"] = state.get("insert_i", -1) + 1
        if state["insert_i"] >= 10 and not state.get("rounds"):
            inserts[state["insert_i"]].limit = 0       # the extra stages are for a search only
        here, _ = path.pose(q, opening)
        goal = state["mouth"].copy()
        bottom = goal[2] - state["depth"]
        probe = state.get("probe")
        order = state.setdefault("order", [0, 1, 2, 3])
        if probe is not None:
            # A stall above the depth is a tip on the chamfer or the rim: try 3 mm each way under a light
            # press and carry on down from the first side that lets the bolt sink (that side first next time).
            tried = probe["tried"]
            if here[2] < probe["z"] - .002:
                side = order[tried - 1]
                state["order"] = [side] + [i for i in order if i != side]
                state["mouth"][:2] = probe["xy"] + SEAT_PROBE * np.asarray(probes[side])
                state["probe"] = probe = None
                state["lower_start"] = None
                goal = state["mouth"].copy()
            elif tried < len(probes):
                probe["tried"] = tried + 1
                return np.r_[probe["xy"] + SEAT_PROBE * np.asarray(probes[order[tried]]), here[2] - .004]
            else:
                state["mouth"][:2] = probe["xy"]
                state["probe"] = None
                state["frozen"] = True
                goal = state["mouth"].copy()
        previous = state.get("lower_start")
        stalled = state.get("frozen", False) or (previous is not None and previous - here[2] < .0015)
        state["lower_start"] = here[2]
        state["stalled"] = stalled and here[2] - bottom > .005
        if state["stalled"] and not state.get("frozen") and state.get("rounds", 0) < 4:
            state["rounds"] = state.get("rounds", 0) + 1
            state["probe"] = {"xy": here[:2].copy(), "z": float(here[2]), "tried": 1}
            return np.r_[here[:2] + SEAT_PROBE * np.asarray(probes[state["order"][0]]), here[2] - .004]
        hold = stalled or here[2] - bottom < .002
        if hold:
            for stage in inserts[state["insert_i"]:]:
                stage.limit = 0                        # at depth, or stopped for good: release now, not after idle stages
        goal[2] = here[2] if hold else max(bottom, here[2] - .009)
        return goal

    def tapping():
        return bool(state.get("rounds")) or leaning or state["depth"] < requested_depth - .010

    release_opening = .80

    def release(kin, q, log):
        here, _ = path.pose(q, opening)
        reach_change = kin.finger_reach(release_opening) - kin.finger_reach(opening)
        return here + reach_change * state["rotation"][:, 2]

    def clear_fingers(kin, q, log):
        here, rot = path.pose(q, release_opening)
        for back in (.045, .034, .022, .012):
            out = here - back * rot[:, 2] + .040 * UP
            end = path.solve(q, release_opening, out, rot)
            if end is not None and path.segment(q, end, release_opening, seat[2]):
                return out
        return here + .045 * UP

    stages += [Stage("held-look", line_up, final_rot, 0., 90, "reached"),
               Stage("bore-approach", approach, final_rot, 0., 85, "reached"),
               Stage("bore-align", approach, final_rot, 0., 12, "count")]
    inserts = [Stage(f"insert-{i + 1}", lower, final_rot, 0., 8, "count") for i in range(16)]
    stages += inserts
    stages += _seat_stages(opening, final_rot, lambda log: tapping(), lambda log: False)
    stages += [Stage("release", release, final_rot, release_opening, 24, "count"),
               Stage("clear-fingers", clear_fingers, final_rot, release_opening, 85, "reached")]
    stages += _tap_stages(seat, float(seat[2]) + bolt.head_height - sink, pad, release_opening, tapping)
    if bolt.length < .08:
        stages += _return_after_m24(path, release_opening, fixture)
    return stages
