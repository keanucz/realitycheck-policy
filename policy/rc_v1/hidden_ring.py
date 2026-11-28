"""Hidden pattern 'washer around a standing bolt' as a stage plan for the rc_v1 runner. Numpy only.

    plan_washer_on_bolt(kin, q, washer, bolt, fixture=None) -> list[Stage]

The engine's goal {part: washer, on: <bolt>}: a washer around the shank of a bolt standing on its head,
resting on the head (tabletop.Goal; the fit test is bolt.diameter < washer.hole < bolt.across_flats).
Ported from Tika's privileged expert (tikadevin/modal-vla-ik @9ebf5d5, experiments/modal_rc/expert.py,
_plan_place 'Drop washer onto standing bolt'): pick the washer flat, carry it high over the bolt,
lower it to 20 mm above the tip, slide it down the shank to 22 mm above the head's bearing face and let go.

Inputs: washer and bolt are perception.PartEstimate. The bolt should carry pose == "standing" and, when
available, head_xyz / tip_xyz (bolt_strategies.with_pose); without them the bolt's xy and the drawing
(standing on its head on the table) are used. Raises ValueError for cases it declines.
"""
from __future__ import annotations

import numpy as np

from .geometry import CELL
from .strategy import HOVER_Z, Stage, pick_stages

CLEAR_ABOVE_TIP = 0.055      # washer centre this far above the tip while carrying over the bolt
ALIGN_ABOVE_TIP = 0.020      # washer centre this far above the tip before sliding it down
DROP_ABOVE_HEAD = 0.022      # washer centre this far above the head's bearing face when let go


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def bolt_heights(bolt) -> tuple[np.ndarray, float, float]:
    """(xy of the shank, world z of the head's bearing face, world z of the tip) for a standing bolt."""
    b = CELL["parts"][bolt.part_id]
    head, tip = getattr(bolt, "head_xyz", None), getattr(bolt, "tip_xyz", None)
    if head is not None and tip is not None:
        head, tip = np.asarray(head, float), np.asarray(tip, float)
        up = _unit(tip - head)
        if up[2] < 0.8:
            raise ValueError("bolt is not standing upright (tip not above head)")
        under_head = head + 0.5 * b["head_height"] * up
        return under_head[:2], float(under_head[2]), float(tip[2])
    # Drawing only: standing on its head on the table.
    total = b["head_local_x"] + 0.5 * b["head_height"] - b["tip_x"]
    return np.asarray(bolt.xy, float), float(b["head_height"]), float(total)


def plan_washer_on_bolt(kin, q, washer, bolt, fixture=None) -> list[Stage]:
    w = CELL["parts"].get(washer.part_id)
    b = CELL["parts"].get(bolt.part_id)
    if w is None or w["shape"] != "washer" or b is None or b["shape"] != "bolt":
        raise ValueError("needs a washer and a bolt")
    if not (b["diameter"] < w["hole"] < b["across_flats"]):
        raise ValueError(f"{washer.part_id} does not fit over {bolt.part_id}'s shank under its head")
    pose = getattr(bolt, "pose", None)
    if pose not in (None, "standing"):
        raise ValueError(f"bolt must stand on its head (pose {pose!r})")
    base_xy, under_head_z, tip_z = bolt_heights(bolt)

    pick = pick_stages(kin, q, np.asarray(washer.xy, float), np.array([1.0, 0.0]))
    grasp_rot = np.asarray(pick[1].rotation, float)
    grasp_point = np.asarray(pick[1].target, float)
    thick = max(w.get("thickness") or 0.0, 0.003)
    centre_at_grasp = np.r_[np.asarray(washer.xy, float), 0.5 * thick]
    c_tool = grasp_rot.T @ (centre_at_grasp - grasp_point)   # washer centre in the tool frame (rigid grasp)

    def gp_for_centre(z: float) -> np.ndarray:
        return np.r_[base_xy, z] - grasp_rot @ c_tool

    high = gp_for_centre(tip_z + CLEAR_ABOVE_TIP)
    high[2] = max(high[2], HOVER_Z)
    drop = gp_for_centre(under_head_z + DROP_ABOVE_HEAD)
    return pick + [
        Stage("carry", high, grasp_rot, 0.0, 240, "reached"),
        Stage("align", gp_for_centre(tip_z + ALIGN_ABOVE_TIP), grasp_rot, 0.0, 120, "reached"),
        Stage("lower", drop, grasp_rot, 0.0, 110, "reached"),
        Stage("release", drop, grasp_rot, 1.0, 25, "count"),      # 'still' can end before the fingers open
        Stage("retreat", high, grasp_rot, 1.0, 80, "count"),
    ]
