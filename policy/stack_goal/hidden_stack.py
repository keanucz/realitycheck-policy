# Vendored from jooncodex's team release jooncodex-goal-stack-f215cd0 (branch jooncodex/astra-act-pocket @f215cd0), code/policy/rc_v1/hidden_stack.py.
# jooncodex's patched rc_v1/hidden_stack.py (M24/M30 bolts through the washer use the large-bolt insertion plan).
# Only import paths changed. Used ONLY inside stack_goal episodes (see stackmotion.py); policy/rc_v1 is untouched.
"""Hidden pattern 'washer over a bore, then the bolt through it' (engine goal {bolt, seat: bore, on: washer}).

The washer step is fixture.washer_over_hole_stages. This module plans the second step: keanucodex's camera-only
insertion (insert_plan.plan_insert_bolt: pick, turn head-up inside the safety box, insert, release) with its
seat raised by the washer's thickness, so the bolt's tip lines up on the washer's top face and, once let go,
the shank slides through the washer's hole into the bore and the bearing face comes to rest on the washer
(the engine scores the bearing face within its height tolerance of the washer top and the shank within the
bore's clearance of the hole axis; the washer itself must stay within 5 mm of the axis).
"""
from __future__ import annotations

import numpy as np

from ..rc_v1.geometry import CELL
from ..rc_v1.insert_plan import _BOLTS, _plan_large_bolt, plan_insert_bolt
from ..rc_v1.strategy import Stage

WASHER_ID = "washer_m33"


def washer_fits(bolt_id: str, washer_id: str = WASHER_ID) -> bool:
    """The engine's own stack rule: the shank passes the washer's hole and the head does not."""
    bolt, washer = CELL["parts"].get(bolt_id), CELL["parts"].get(washer_id)
    if not bolt or not washer or bolt["shape"] != "bolt" or washer["shape"] != "washer":
        return False
    return bolt["diameter"] < washer["hole"] < bolt["across_flats"]


def plan_bolt_through_washer(kin, q, bolt, seat, fixture, washer_id: str = WASHER_ID) -> list[Stage]:
    """Pick the bolt, turn it head-up and lower it through the washer lying on the bore's mouth.

    `bolt` is a perception.PartEstimate (part_id, pose, head_xyz/tip_xyz or xy + axis_xy tip->head);
    `seat` is the world xyz of the bore's mouth (the washer lies on it). Raises ValueError to decline."""
    if not washer_fits(bolt.part_id, washer_id):
        raise ValueError(f"{washer_id} does not stack on {bolt.part_id} (its head would pass the washer's hole)")
    thickness = float(CELL["parts"][washer_id]["thickness"])
    raised = np.asarray(seat, float) + np.array([0.0, 0.0, thickness])
    if _BOLTS[bolt.part_id].length > .05:
        return _plan_large_bolt(kin, q, bolt, raised, fixture, _BOLTS[bolt.part_id])
    return plan_insert_bolt(kin, q, bolt, raised, fixture)


def plan_washer_over_bore(kin, q, washer, grasp_rot, grasp_point, fixture, seat_name: str) -> list[Stage]:
    """Washer flat and centred on a bore's mouth (tighter than fixture.washer_over_hole_stages).

    The washer's offset in the hand comes from where the pads REALLY were when they closed (the runner logs
    each stage's final grip point; the planned grasp point can be up to 4 mm off, which put washers 4-7 mm off
    the axis: the tolerance is 5 mm and an M30 shank has only 2 mm of clearance through the washer's hole).
    Load these stages right after the pick stages (they read the 'close' entry of the runner's log)."""
    from ..rc_v1.geometry import fixture_to_world, keypoint_local3
    from ..rc_v1.strategy import HOVER_Z
    seat = CELL["seats_nominal_world"][seat_name]
    p = CELL["parts"][washer.part_id]
    thick = max(p.get("thickness") or 0.0, 0.003)
    mouth = fixture_to_world(keypoint_local3(seat_name), *fixture)
    centre_at_grasp = np.r_[washer.xy, 0.5 * thick]
    target_centre = np.r_[mouth[:2], seat["top_z"] + 0.5 * thick + 0.002]

    def grip_target(kin, q, log, dz=0.0):
        closed = next((e for e in reversed(log) if e.get("stage") == "close" and e.get("grip_point")), None)
        realised = np.asarray(closed["grip_point"], float) if closed else np.asarray(grasp_point, float)
        c_tool = grasp_rot.T @ (centre_at_grasp - realised)
        return target_centre - grasp_rot @ c_tool + np.array([0.0, 0.0, dz])

    hover_z = max(HOVER_Z + 0.04, target_centre[2] + 0.10)
    return [Stage("carry", lambda kin, q, log: np.r_[grip_target(kin, q, log)[:2], hover_z], grasp_rot, 0.0, 240, "reached"),
            Stage("lower", lambda kin, q, log: grip_target(kin, q, log, 0.010), grasp_rot, 0.0, 110, "reached"),
            Stage("washer-settle", lambda kin, q, log: grip_target(kin, q, log), grasp_rot, 0.0, 20, "count"),
            Stage("release", lambda kin, q, log: grip_target(kin, q, log), grasp_rot, 1.0, 60, "still"),
            Stage("lift-off", lambda kin, q, log: grip_target(kin, q, log, 0.06), grasp_rot, 1.0, 40, "count"),
            Stage("retreat", lambda kin, q, log: np.r_[grip_target(kin, q, log)[:2], hover_z], grasp_rot, 1.0, 60, "count")]
