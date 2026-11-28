"""Fixture placements as stage plans: a nut into its matching hex pocket, a lying bolt into its matching hole.

Ported from Tika's privileged expert (experiments/es/fixture_expert.py) to camera-only inputs: the part's
pose comes from perception once, and after the grasp the part is assumed rigid in the hand (an ablation of
that expert kept 26/30 with this assumption and up to ~2 mm of perception error, natalie/perception).
The bolt plan is a fallback until keanucodex's camera-only insertion recipe plugs in.
"""
from __future__ import annotations

import math

import numpy as np

from .geometry import CELL, NOMINAL, fixture_to_world, keypoint_local3
from .insert_plan import _Path, _rotate, _route_stages
from .strategy import HOVER_Z, TABLE_CLEARANCE, Stage, at, tool_rotation

UP = np.array([0.0, 0.0, 1.0])
LARGE_NUTS = ("nut_m24", "nut_m30", "nut_m36")   # the M24 too: its old drop-in path missed the pocket (natalie/pocket-fix 9e2acb7)
NUT_HOLD_OPENING = {"nut_m24": .304, "nut_m30": .364, "nut_m36": .418}   # gripper opening across the flats
NUT_ABOVE = 0.004          # nut bottom this far above the pocket floor when let go
BOLT_TURN_Z = 0.28         # grip point height while turning a bolt head-up (its 5 cm shank hangs below)
BOLT_RELEASE_DEPTH = 0.015  # tip this far below the bore mouth when let go (keanucodex's recipe)
BOLT_PINCH_FROM_ORIGIN = 0.007  # metres toward the head from the bolt's origin (~ its centre of mass)


def seat_for(part_id: str) -> str | None:
    """The matching seat of a kit part: its bore for a bolt, its hex pocket for a nut."""
    if part_id.startswith("bolt_m"):
        return "bore_m" + part_id.split("_m")[1].split("x")[0]
    if part_id.startswith("nut_m") and part_id in ("nut_m24", "nut_m30", "nut_m36"):
        return "hex_m" + part_id.split("_m")[1]
    return None


def seat_world(name: str, fixture) -> np.ndarray:
    return fixture_to_world(keypoint_local3(name), *fixture)


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def _rot90(v):
    return np.array([-v[1], v[0]])


# ---------------------------------------------------------------- nut
def nut_grasp_axis(part, current=None) -> np.ndarray:
    """Axis to pass to pick_stages so the fingers close across two flats (closing = a flat normal)."""
    if part.flat_yaw is None:
        return np.asarray(part.axis_xy, float)
    flat = part.flat_yaw
    if part.part_id in LARGE_NUTS and current is not None:
        yaw = math.atan2(current[1, 1], current[0, 1])
        flat += round((yaw - flat) / (math.pi / 3)) * (math.pi / 3)
    n = np.array([math.cos(flat), math.sin(flat)])
    return _rot90(n)  # tool_rotation closes across its axis argument, i.e. along the normal


def washer_over_hole_stages(kin, q, part, grasp_rot, grasp_point, fixture, seat_name) -> list[Stage]:
    """A washer lying flat, centred over a bore's mouth (the engine's 'washer in a hole' goal)."""
    seat = CELL["seats_nominal_world"][seat_name]
    p = CELL["parts"][part.part_id]
    thick = max(p.get("thickness") or 0.0, 0.003)
    mouth = seat_world(seat_name, fixture)
    c_tool = grasp_rot.T @ (np.r_[part.xy, 0.5 * thick] - grasp_point)
    gp = np.r_[mouth[:2], seat["top_z"] + 0.5 * thick + 0.003] - grasp_rot @ c_tool
    hover = np.r_[gp[:2], max(HOVER_Z + 0.04, gp[2] + 0.08)]
    return [Stage("carry", hover, grasp_rot, 0.0, 240, "reached"),
            Stage("lower", gp, grasp_rot, 0.0, 110, "reached"),
            Stage("release", gp, grasp_rot, 1.0, 80, "still"),
            Stage("retreat", hover, grasp_rot, 1.0, 80, "count")]


def nut_place_stages(kin, q, part, grasp_rot, grasp_point, fixture, seat_name=None) -> list[Stage]:
    seat_name = seat_name or seat_for(part.part_id)
    seat = CELL["seats_nominal_world"][seat_name]
    p = CELL["parts"][part.part_id]
    pocket = seat_world(seat_name, fixture)
    if part.part_id in LARGE_NUTS:
        return _place_large_nut(kin, part, grasp_rot, grasp_point, fixture, seat, p, pocket)
    centre_at_grasp = np.r_[part.xy, 0.5 * p["thickness"]]
    c_tool = grasp_rot.T @ (centre_at_grasp - grasp_point)
    # Pocket flat normals every 60 deg, turned with the fixture; pick the one nearest the current closing.
    normal = seat["flat_normal_yaw"] + (fixture[2] - NOMINAL["yaw"])
    cur = math.atan2(grasp_rot[1, 1], grasp_rot[0, 1])
    k = round((cur - normal) / (math.pi / 3))
    yaw = normal + k * math.pi / 3
    closing = np.array([math.cos(yaw), math.sin(yaw)])
    rot = tool_rotation(_rot90(closing), grasp_rot)
    target_centre = np.r_[pocket[:2], seat["floor_z"] + 0.5 * p["thickness"] + NUT_ABOVE]
    gp = target_centre - rot @ c_tool
    hover = np.r_[gp[:2], max(HOVER_Z + 0.04, gp[2] + 0.08)]
    return [Stage("carry", hover, rot, 0.0, 240, "reached"),
            Stage("lower", gp, rot, 0.0, 110, "reached"),
            Stage("release", gp, rot, 1.0, 80, "still"),
            Stage("retreat", hover, rot, 1.0, 80, "count")]


def _nut_pick_pose(kin, q, part):
    kin.set_joints(q)
    current = kin.rotation()
    rotation = tool_rotation(nut_grasp_axis(part, current), current)
    return np.r_[part.xy, .041], rotation


def nut_approach_stages(kin, q, part) -> list[Stage]:
    """Travel over a flat nut with the jaws perpendicular to one pair of flats."""
    point, rotation = _nut_pick_pose(kin, q, part)
    above = point + .155 * UP
    return _route_stages(_Path(kin), above, rotation, 1., 1., "nut-approach", .155)


def nut_pick_stages(kin, q, part) -> list[Stage]:
    """Settle the open pads before closing so the nut cannot skate along the table."""
    point, rotation = _nut_pick_pose(kin, q, part)
    above = point + .155 * UP
    return [
        Stage("descend", point, rotation, 1., 100, "reached"),
        Stage("nut-pinch-height", point, rotation, 1., 14, "count"),
        Stage("close", point, rotation, 0., 27, "count"),
        Stage("lift", above, rotation, 0., 105, "reached"),
    ]


def nut_lay_flat_stages(kin, q, part) -> list[Stage]:
    """Tip an edge-standing nut over its bottom flat, then let the policy look again."""
    p = CELL["parts"][part.part_id]
    path = _Path(kin)
    axis = _unit(np.asarray(part.axis_xy, float))
    if np.linalg.norm(axis) < .9:
        raise ValueError("on-edge nut needs a face normal")
    kin.set_joints(q)
    current = kin.rotation()
    # The pusher's lower edge reaches the upper rim of an on-edge nut and clears a flat one.
    pad_half = kin.model.geom_size[kin.pads[0]]
    z = p["thickness"] + pad_half[1] + .007
    forward = -axis if axis @ part.xy > 0. else axis
    for direction in (forward, -forward):
        walk = np.r_[direction, 0.]
        start = np.r_[part.xy, z] - (.5 * p["thickness"] + pad_half[0] + .011) * walk
        finish = np.r_[part.xy, z] + .015 * walk
        above = start + .145 * UP
        rotation = tool_rotation(direction, current)
        high = path.solve(q, 1., above, rotation)
        if high is None or not path.segment(q, high, 1., .16):
            continue
        low = path.solve(high, 0., start, rotation)
        end = None if low is None else path.solve(low, 0., finish, rotation)
        if end is None or not path.segment(low, end, 0., z - .006):
            continue
        progress = {}

        def push(kin, q, log):
            kin.set_joints(q)
            here = kin.grip_point(0.)
            distance = float((here - start) @ walk)
            previous = progress.get("distance")
            progress["distance"] = distance
            if previous is not None and distance - previous < .0008:
                progress["stalled"] = True
            step = 0. if progress.get("stalled") else .0052
            return start + min(float((finish - start) @ walk), distance + step) * walk

        def lift_away(kin, q, log):
            kin.set_joints(q)
            return np.r_[kin.grip_point(0.)[:2], above[2]]

        stages = _route_stages(path, above, rotation, 1., 1., "nut-edge-approach", .16, end=high)
        stages += [
            Stage("nut-pusher-close", above, rotation, 0., 23, "count"),
            Stage("nut-pusher-descend", start, rotation, 0., 100, "reached"),
            Stage("nut-pusher-align", start, rotation, 0., 10, "count"),
        ]
        stages += [Stage(f"nut-tip-{i + 1}", push, rotation, 0., 6, "count") for i in range(12)]
        stages += [Stage("nut-tip-clear", lift_away, rotation, 0., 95, "reached"),
                   Stage("nut-tip-settle", lift_away, rotation, 1., 12, "count")]
        return stages
    raise ValueError("no safe on-edge nut tipping path")


def _place_large_nut(kin, part, grasp_rot, grasp_point, fixture, seat, dimensions, pocket):
    """Align the held flats, settle over the chamfer, then open above the rim."""
    thickness = dimensions["thickness"]
    target_yaw = seat["flat_normal_yaw"] + fixture[2] - NOMINAL["yaw"]
    source_yaw = part.flat_yaw
    if source_yaw is None:
        source_yaw = math.atan2(grasp_rot[1, 1], grasp_rot[0, 1])
    turn = (target_yaw - source_yaw + math.pi / 6) % (math.pi / 3) - math.pi / 6
    rot = _rotate(UP, turn) @ grasp_rot
    centre_at_grasp = np.r_[part.xy, .5 * thickness]
    rim_clearance = float(kin.model.geom_size[kin.pads[0]][1]) + .004
    opening = NUT_HOLD_OPENING[part.part_id]
    release_opening = .64
    targets = {}

    def carry(kin, q, log):
        close = next((entry for entry in reversed(log)
                      if entry["stage"] == "close" and "grip_point" in entry), None)
        actual = np.asarray(close["grip_point"]) if close is not None else grasp_point
        offset = grasp_rot.T @ (centre_at_grasp - actual)
        offset[1] = 0.  # closing centres the nut between the flats
        target_centre = np.r_[pocket[:2], seat["floor_z"] + .5 * thickness + NUT_ABOVE]
        grip = target_centre - rot @ offset
        grip[2] = max(grip[2], seat["top_z"] + rim_clearance)
        targets["lower"] = grip
        targets["hover"] = grip + .027 * UP
        targets["carry"] = grip + .080 * UP
        return targets["carry"]

    def release(kin, q, log):
        kin.set_joints(q)
        reach = kin.finger_reach(release_opening) - kin.finger_reach(opening)
        return kin.grip_point(opening) + reach * rot[:, 2]

    return [
        Stage("carry", carry, rot, 0., 240, "reached"),
        Stage("pocket-hover", lambda kin, q, log: targets["hover"], rot, 0., 100, "reached"),
        Stage("pocket-align", lambda kin, q, log: targets["hover"], rot, 0., 10, "count"),
        Stage("lower", lambda kin, q, log: targets["lower"], rot, 0., 70, "reached"),
        Stage("pocket-settle", lambda kin, q, log: targets["lower"], rot, 0., 12, "count"),
        Stage("release", release, rot, release_opening, 25, "count"),
        Stage("retreat", lambda kin, q, log: targets["carry"], rot, 1., 90, "reached"),
    ]


# ---------------------------------------------------------------- bolt (fallback insertion)
def bolt_pinch(part) -> np.ndarray:
    com_x = CELL["parts"][part.part_id]["com"][0]
    origin = np.asarray(part.xy) - com_x * np.asarray(part.axis_xy)
    return origin + BOLT_PINCH_FROM_ORIGIN * np.asarray(part.axis_xy)


def bolt_insert_stages(kin, q, part, grasp_rot, grasp_point, fixture, seat_name=None) -> list[Stage]:
    """Lying bolt already pinched across its shank: turn it head-up over its bore, lower the tip in, let go."""
    p = CELL["parts"][part.part_id]
    seat_name = seat_name or seat_for(part.part_id)
    hole = seat_world(seat_name, fixture)
    axis = np.r_[_unit(part.axis_xy), 0.0]            # tip -> head, world
    com_x = p["com"][0]
    origin = np.r_[np.asarray(part.xy) - com_x * axis[:2], 0.5 * p["diameter"]]
    tip = origin + p["tip_x"] * axis
    t_tool = grasp_rot.T @ (tip - grasp_point)
    a_tool = grasp_rot.T @ axis
    e_y = np.array([0.0, 1.0, 0.0])                    # finger-closing axis of the tool frame
    a_h = _unit(a_tool - a_tool[1] * e_y)
    radial = _unit(np.r_[hole[:2], 0.0] * [1, 1, 0])   # robot base at the world xy origin
    y_new = _unit(np.cross(radial, UP))
    rot = np.column_stack([UP, y_new, np.cross(UP, y_new)]) @ np.column_stack([a_h, e_y, np.cross(a_h, e_y)]).T
    # The tool must point outward, away from the robot base: then the wrist (about 0.35 m behind the
    # grasp with the tool level) stays on the robot's side, inside the safety box. Turning 180 deg about
    # vertical keeps the bolt head-up and flips that direction.
    if rot[:, 2] @ radial < 0:
        rz = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
        rot = rz @ rot

    def gp_for_tip(dz):
        return np.r_[hole[:2], hole[2] + dz] - rot @ t_tool

    above = np.r_[hole[:2] - 0.10 * radial[:2], BOLT_TURN_Z]
    final = gp_for_tip(-BOLT_RELEASE_DEPTH)
    return ([Stage("turn", above, rot, 0.0, 240, "reached"),
             Stage("over", gp_for_tip(0.06), rot, 0.0, 160, "reached"),
             Stage("align", gp_for_tip(0.015), rot, 0.0, 120, "reached"),
             Stage("lower", final, rot, 0.0, 110, "reached")]
            + spiral_search(final, rot)
            + [Stage("release", lambda kin, q, log: kin.grip_point(0.0), rot, 1.0, 80, "still"),
               Stage("retreat", lambda kin, q, log: kin.grip_point(0.0) + np.r_[0.0, 0.0, 0.12], rot, 1.0, 80, "count")])


SPIRAL_POINTS = 14          # positions on the search spiral
SPIRAL_R = (0.002, 0.009)   # metres: inner and outer radius
SPIRAL_STEPS = 7            # control steps spent moving to each point
SPIRAL_PRESS = 0.004        # metres below the stalled height while searching (a gentle press)
INSERTED_WITHIN = 0.006     # metres: a grip point this close to the final height means the tip went in


def _inserted(final, log) -> bool:
    last = next((e for e in reversed(log) if e.get("grip_point")), None)
    return last is not None and last["grip_point"][2] <= final[2] + INSERTED_WITHIN


def spiral_search(final, rot) -> list[Stage]:
    """Peg-in-hole without a force sensor: if lowering stalled on the fixture top (tip off the hole), trace
    a widening spiral round the target while pressing gently until the tip drops in, then push to depth.
    Each point is a lazy stage: once the grip point is down at the final height it stays put."""
    final = np.asarray(final, float)
    stages = []
    for i in range(SPIRAL_POINTS):
        r = SPIRAL_R[0] + (SPIRAL_R[1] - SPIRAL_R[0]) * i / max(1, SPIRAL_POINTS - 1)
        ang = i * 2.4  # golden-angle steps spread the points round the circle

        def target(kin, q, log, r=r, ang=ang):
            here = kin.grip_point(0.0)
            if _inserted(final, log) or here[2] <= final[2] + INSERTED_WITHIN:
                return np.r_[here[:2], min(here[2], final[2])]
            return np.r_[final[:2] + r * np.array([math.cos(ang), math.sin(ang)]), here[2] - SPIRAL_PRESS]
        stages.append(Stage(f"spiral-{i + 1}", target, rot, 0.0, SPIRAL_STEPS, "count"))
    stages.append(Stage("push", lambda kin, q, log: np.r_[kin.grip_point(0.0)[:2], final[2]], rot, 0.0, 30, "count"))
    return stages
