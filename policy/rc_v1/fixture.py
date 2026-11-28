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
from .strategy import HOVER_Z, TABLE_CLEARANCE, Stage, at, tool_rotation

UP = np.array([0.0, 0.0, 1.0])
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
def nut_grasp_axis(part) -> np.ndarray:
    """Axis to pass to pick_stages so the fingers close across two flats (closing = a flat normal)."""
    if part.flat_yaw is None:
        return np.asarray(part.axis_xy, float)
    n = np.array([math.cos(part.flat_yaw), math.sin(part.flat_yaw)])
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
