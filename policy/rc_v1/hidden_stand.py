"""Hidden pattern 'stand a bolt on its head inside the tray' as a plan for rc_v1's unmodified Mover.

Engine goal {part, seat: tray, pose: standing}: the bolt rests on its head (shank up) in the tray.

  standing start  the bolt already stands on its head: pinch the shank near its top from above, carry it
                  over the tray with the tool kept pointing down, lower until the head meets the floor, let go
                  and lift straight up (so the open fingers do not knock it).
  lying start     pinch the shank near its tip from above (keeps the fingers high once the bolt hangs head
                  down), lift, turn the bolt head-DOWN over the tray with keanucodex's safe turn search
                  (insert_plan._Path.upright: it checks the safety box, J1/J3 and self-contact along the
                  joint path), lower until the head meets the floor, let go, back the fingers out.
  leaning start   declined (ValueError) before any motion: from Keanu's tilted leaning grasp no head-down pose
                  passes the safety checks; it needs a lay-flat, re-look and re-pick first.

Motion ported from Tika's privileged expert (tikadevin/modal-vla-ik@9ebf5d5, experiments/modal_rc/expert.py,
'Stand bolt on its head in tray': horizontal approach with the bolt axis pointing down, then back out along
the tool axis). seat = world xyz of the tray middle (its floor height), fixture = (x, y, yaw).
"""
from __future__ import annotations

import os

import numpy as np

from .insert_plan import _BOLTS, TURN_WAYPOINTS, UP, _endpoints, _Path, _unit
from .strategy import HOVER_Z, TABLE_CLEARANCE, Stage

GRASP_FROM_TIP = {"bolt_m16x50": .015, "bolt_m24x70": .018, "bolt_m30x100": .022}  # pinch this far from the tip
FLOOR_CLEAR = .003          # head face this far above the tray floor at the end of the planned lowering
STAND_LIFT_Z = .27          # grip-point height for the turn (a hanging M30 is 0.12 m long)
DOWN = np.array([0., 0., -1.])


def _down_rotation(kin, q, closing):
    """Tool pointing down, fingers closing along horizontal `closing` (the nearer of its two signs)."""
    kin.set_joints(q)
    closing = _unit(np.r_[closing[:2], 0.])
    if closing @ kin.rotation()[:, 1] < 0:
        closing = -closing
    return np.column_stack((np.cross(closing, DOWN), closing, DOWN))


def _release_stages(path, opening, release_opening, final_rotation, floor_z, back_out=True):
    def release_target(kin, q, log):
        kin.set_joints(q)
        return kin.grip_point(opening)

    def clear_fingers(kin, q, log):
        here, rot = path.pose(q, release_opening)
        if not back_out:
            return here + .060 * UP
        for back in (.040, .028, .016, 0.):
            clear = here - back * rot[:, 2] + (.010 + .4 * (.040 - back)) * UP
            end = path.solve(q, release_opening, clear, rot)
            if end is not None and path.segment(q, end, release_opening, floor_z + .010):
                return clear
        return here + .030 * UP

    def retreat(kin, q, log):
        kin.set_joints(q)
        return kin.grip_point(release_opening) + .080 * UP

    return [Stage("release", release_target, final_rotation, release_opening, 25, "count"),
            Stage("clear-fingers", clear_fingers, final_rotation, release_opening, 70, "reached"),
            Stage("retreat", retreat, final_rotation, release_opening, 85, "reached"),
            Stage("settle", lambda kin, q, log: kin.grip_point(release_opening), final_rotation,
                  release_opening, 12, "count")]


def _plan_standing(kin, q, part, seat, bolt, head, tip):
    """Already on its head: pick the shank from above, carry, set it down on its head, let go upward."""
    path = _Path(kin)
    total = bolt.length + bolt.head_height
    base = np.r_[(np.asarray(head[:2]) + np.asarray(tip[:2])) / 2, 0.]   # where it stands
    top_z = max(float(tip[2]), total * .95)
    grip_z = top_z - GRASP_FROM_TIP[part.part_id]
    across = _unit(np.r_[base[:2] - [0., 0.], 0.])          # close across the line of sight from the base
    rotation = _down_rotation(kin, q, np.cross(across, UP))
    point = np.r_[base[:2], grip_z]
    hover = np.r_[base[:2], max(HOVER_Z + .05, top_z + .09)]
    grip_above_bottom = grip_z                               # the head rests on the table at z = 0
    target = np.r_[np.asarray(seat[:2]), float(seat[2]) + FLOOR_CLEAR + grip_above_bottom]
    carry = np.r_[target[:2], max(hover[2], target[2] + .08)]
    opening = bolt.held_opening
    return ([Stage("approach", hover, rotation, 1., 150, "reached"),
             Stage("descend", point, rotation, 1., 100, "reached"),
             Stage("close", point, rotation, 0., 25, "count"),
             Stage("lift", hover, rotation, 0., 105, "reached"),
             Stage("carry", carry, rotation, 0., 200, "reached"),
             Stage("lower", target - .004 * UP, rotation, 0., 90, "reached"),
             Stage("lower-settle", target - .004 * UP, rotation, 0., 8, "count")]
            + _release_stages(path, opening, bolt.release_opening, rotation, float(seat[2]), back_out=False))


def plan_stand_in_tray(kin, q, part, seat, fixture) -> list[Stage]:
    """Whole pick, (turn), stand-on-its-head and retreat plan for a lying or standing bolt."""
    bolt = _BOLTS.get(part.part_id)
    if bolt is None:
        raise ValueError(f"unsupported bolt: {part.part_id}")
    seat = np.asarray(seat, float)
    q = np.asarray(q, float)
    head, tip = _endpoints(part, bolt)
    if part.pose == "standing":
        return _plan_standing(kin, q, part, seat, bolt, head, tip)
    if part.pose == "leaning":
        # Tried: Keanu's leaning grasp lifts it (tilted ~55 deg in the hand), but no head-down pose from that
        # grasp passes the safety-box / J1-J3 path checks (stand_24 seeds 0, 5, 7). Needs lay-flat + re-look +
        # re-pick (Tika's expert does that with true poses). Decline before motion so other goals still run.
        raise ValueError("a leaning bolt needs a lay-flat and re-pick before it can be stood in the tray")

    axis = _unit(head - tip)                                  # tip -> head, world
    along = _unit(np.r_[axis[:2], 0.])
    rotation = _down_rotation(kin, q, np.cross(along, UP))    # fingers close across the shank
    kin.set_joints(q)
    pinch = tip + GRASP_FROM_TIP[part.part_id] * axis
    point = np.r_[pinch[:2], TABLE_CLEARANCE + kin.pad_half_height() + .002]
    hover = np.r_[point[:2], max(point[2] + .10, head[2] + .08)]
    lift = np.r_[point[:2], STAND_LIFT_Z]
    stages = [Stage("approach", hover, rotation, 1., 150, "reached"),
              Stage("descend", point, rotation, 1., 100, "reached"),
              Stage("pinch-height", point, rotation, 1., 10, "count"),
              Stage("close", point, rotation, 0., 25, "count"),
              Stage("lift", lift, rotation, 0., 105, "reached")]

    def geometry(log):
        realised = np.asarray(log[-2]["grip_point"], float)          # pad centre where the fingers closed
        bottom = head + .5 * bolt.head_height * axis                   # the head's face, world, at the grasp
        return rotation.T @ (bottom - realised), rotation.T @ (-axis)  # the tip-ward axis must point up

    return stages + _turn_and_stand(kin, bolt, rotation, seat, geometry)


def _turn_and_stand(kin, bolt, rotation, seat, geometry) -> list[Stage]:
    """After a lift: turn the held bolt head-down over the tray, lower in short steps until the head meets
    the floor, let go and back out. geometry(log) -> (head face, tip-ward axis) in the grasp's tool frame."""
    opening = bolt.held_opening
    path = _Path(kin)
    floor = np.r_[seat[:2], float(seat[2]) + FLOOR_CLEAR]     # where the head's face should end up
    state = {}

    def transfer_target(kin, actual_q, log):
        state["bottom"], state["up"] = geometry(log)
        here, _ = path.pose(actual_q, opening)
        cached = path.upright(actual_q, opening, state["bottom"], state["up"], floor, STAND_LIFT_Z, 0.)
        if cached is not None:
            state["cached_turn"] = (actual_q.copy(), cached)
            return here
        for xy_offset in ((.04, -.12), (-.06, -.11), (.04, .12), (-.08, .08)):
            waypoint = np.r_[floor[:2] + xy_offset, STAND_LIFT_Z]
            transfer_q = path.solve(actual_q, opening, waypoint, rotation)
            if transfer_q is None or not path.segment(actual_q, transfer_q, opening, .185):
                continue
            if path.upright(transfer_q, opening, state["bottom"], state["up"], floor, STAND_LIFT_Z, 0.) is not None:
                return waypoint
        raise ValueError("no safe head-down turn after lift")

    stages = [Stage("transfer", transfer_target, rotation, 0., 120, "reached")]

    def turn_point(kin, actual_q, log, index):
        if index == 0:
            ct = state.pop("cached_turn", None)
            turn = (ct[1] if ct is not None and np.max(np.abs(actual_q - ct[0])) < 2e-3
                    else path.upright(actual_q, opening, state["bottom"], state["up"], floor, STAND_LIFT_Z, 0.))
            if turn is None:
                raise ValueError("no safe head-down turn from measured joints")
            end, state["rotation"] = turn
            state["waypoints"] = [path.pose(c, opening)
                                  for c in np.linspace(actual_q, end, TURN_WAYPOINTS + 1)[1:]]
        return state["waypoints"][index][0]

    for i in range(TURN_WAYPOINTS):
        stages.append(Stage(f"turn-{i + 1}", lambda kin, q, log, i=i: turn_point(kin, q, log, i),
                            lambda kin, q, log, i=i: state["waypoints"][i][1], 0., 55, "reached"))

    def rot(kin, q, log):
        return state["rotation"]

    def step_down(kin, q, log):
        # The bolt may slide in the fingers while it hangs head down, so the floor can come early: go down
        # in short lazy steps from where the hand really is, and simply stop when the head meets the floor.
        if "centre" not in state:
            state["centre"] = floor - state["rotation"] @ state["bottom"]
        kin.set_joints(q)
        here = kin.grip_point(opening)
        final = state["centre"][2] - .004
        if SOFT_LOWER:
            # Soft touch-down (RC_STAND_SOFT): once a short stage ends STALL_SHORT above its target the head is on the
            # floor; do not keep commanding DESCENT_STEP below the stalled hand (that push reached 175-235 N on
            # stand_16/24/30), and take shorter steps over the last SOFT_ZONE above the planned floor.
            last = log[-1] if log else {}
            if (state.get("stalled") or (str(last.get("stage", "")).startswith("lower-") and "target_z" in state
                                         and float(here[2]) - state["target_z"] > STALL_SHORT)):
                state["stalled"] = True        # the head met the floor short of the last target: stay there
                return np.r_[state["centre"][:2], here[2]]
            step = SOFT_STEP if here[2] - final < SOFT_ZONE else DESCENT_STEP
            state["target_z"] = float(max(final, here[2] - step))
            return np.r_[state["centre"][:2], state["target_z"]]
        return np.r_[state["centre"][:2], max(final, here[2] - DESCENT_STEP)]

    stages.extend(Stage(f"lower-{k + 1}", step_down, rot, 0., DESCENT_STEPS, "count") for k in range(DESCENT_STAGES))
    stages.extend(_release_stages(path, opening, bolt.release_opening, rot, float(seat[2])))
    return stages


SOFT_LOWER = os.environ.get("RC_STAND_SOFT", "1") == "1"
STALL_SHORT = .004      # metres: a lowering stage that ended this far above its target has met the floor
SOFT_STEP = .006        # metres per stage over the last SOFT_ZONE above the planned floor
SOFT_ZONE = .03
DESCENT_STEP = .012     # metres below the hand's real height per short lowering stage
DESCENT_STEPS = 5       # control steps per short lowering stage
DESCENT_STAGES = 22     # enough to come down from the turn height to the tray floor
