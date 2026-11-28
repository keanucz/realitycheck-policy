"""Stage-by-stage motion, one action per control step, safe under the always-on protective stop.

Stages follow Keanu's PR #7 executor (approach, descend, close, lift, carry, lower, release, retreat),
with three changes found by testing (natalie/perception):
  * release when lowering stalls a few cm short (the held part already touching down) instead of aborting
  * the flange (tool0) speed is capped well under the 0.6 m/s protective stop (contestants/SAFETY.md)
  * joints 1 and 3 are kept inside their protective-stop ranges
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .kinematics import Kinematics

CONTROL_DT = 0.05
FLANGE_SPEED_CAP = 0.35          # m/s average over a step; the stop is 0.6 m/s on any 5 ms substep
J1_RANGE = (math.radians(-258 + 3), math.radians(-78 - 3))
J3_RANGE = (math.radians(-160 + 3), math.radians(-30 - 3))
REACHED = 0.004                  # metres
TURNED = 0.05                    # radians
GRIPPER_STILL = 0.002
GRIPPER_STILL_STEPS = 4
TABLE_CLEARANCE = 0.003
HOVER_Z = 0.16
RELEASE_Z = 0.07
RELEASE_OPENING = 0.4
STALL_RELEASE = 0.03             # lowering that ends this close to its target lets go anyway


@dataclass
class Stage:
    name: str
    target: np.ndarray           # world grip-point target
    rotation: np.ndarray         # tool frame target
    gripper: float               # 1 open .. 0 closed
    limit: int                   # most steps
    ends_on: str                 # "reached" | "still" | "count"


def tool_rotation(axis_xy, current: np.ndarray) -> np.ndarray:
    """Tool pointing straight down, fingers closing across `axis_xy` (the nearer of the two turns)."""
    axis = np.asarray(axis_xy, float)
    axis = axis / np.linalg.norm(axis)
    closing = np.array([-axis[1], axis[0], 0.0])
    if closing @ current[:, 1] < 0:
        closing = -closing
    down = np.array([0.0, 0.0, -1.0])
    return np.column_stack((np.cross(closing, down), closing, down))


def at(xy, z: float) -> np.ndarray:
    return np.array([xy[0], xy[1], z], float)


class Mover:
    """Runs stages: call `action(joints, opening)` once per control step."""

    def __init__(self, kin: Kinematics):
        self.kin = kin
        self.stages: list[Stage] = []
        self.i = 0
        self.steps = 0
        self.still = 0
        self.last_opening = None
        self.log: list[dict] = []
        self.flange = kin.model.body("tool0").id

    def load(self, stages: list[Stage]) -> None:
        self.stages, self.i, self.steps, self.still, self.last_opening = list(stages), 0, 0, 0, None

    @property
    def done(self) -> bool:
        return self.i >= len(self.stages)

    def _finish(self, distance: float, why: str) -> None:
        st = self.stages[self.i]
        self.log.append({"stage": st.name, "steps": self.steps, "mm_to_go": round(distance * 1000, 1), "end": why})
        self.i += 1
        self.steps, self.still, self.last_opening = 0, 0, None

    def _safe(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        kin = self.kin
        kin.set_joints(q)
        jp = np.zeros((3, kin.model.nv))
        kin.mj.mj_jacBody(kin.model, kin.data, jp, None, self.flange)
        speed = float(np.linalg.norm(jp[:, :6] @ dq)) / CONTROL_DT
        if speed > FLANGE_SPEED_CAP:
            dq = dq * (FLANGE_SPEED_CAP / speed)
        nxt = q + dq
        nxt[0] = np.clip(nxt[0], *J1_RANGE)
        nxt[2] = np.clip(nxt[2], *J3_RANGE)
        return nxt - q

    def action(self, q, opening: float) -> tuple[np.ndarray, float] | None:
        """Joint deltas and gripper target for this step, or None when every stage is finished."""
        q = np.asarray(q, float)
        while not self.done:
            st = self.stages[self.i]
            dq, dist, turn = self.kin.step_towards(q, opening, st.target, st.rotation)
            moved = None if self.last_opening is None else abs(opening - self.last_opening)
            self.still = self.still + 1 if moved is not None and moved < GRIPPER_STILL else 0
            self.last_opening = opening
            if st.ends_on == "reached" and dist < REACHED and turn < TURNED:
                self._finish(dist, "reached")
                continue
            if st.ends_on == "still" and self.still >= GRIPPER_STILL_STEPS:
                self._finish(dist, "still")
                continue
            if self.steps >= st.limit:
                if st.ends_on == "reached" and not (st.name == "lower" and dist < STALL_RELEASE):
                    self._finish(dist, "timeout")
                    self.stages = self.stages[: self.i]  # stop: acting on from a wrong pose does harm
                    return None
                self._finish(dist, "stalled-release" if st.name == "lower" else "count")
                continue
            self.steps += 1
            return self._safe(q, dq), st.gripper
        return None


def pick_stages(kin: Kinematics, q, pinch_xy, axis_xy) -> list[Stage]:
    kin.set_joints(q)
    rot = tool_rotation(axis_xy, kin.rotation())
    grasp_z = TABLE_CLEARANCE + kin.pad_half_height()
    return [Stage("approach", at(pinch_xy, HOVER_Z), rot, 1.0, 200, "reached"),
            Stage("descend", at(pinch_xy, grasp_z), rot, 1.0, 110, "reached"),
            Stage("close", at(pinch_xy, grasp_z), rot, 0.0, 120, "still"),
            Stage("lift", at(pinch_xy, HOVER_Z), rot, 0.0, 90, "reached")]


def place_in_tray_stages(kin: Kinematics, q, grasp_rot: np.ndarray, tray_xy, tray_axis_xy) -> list[Stage]:
    kin.set_joints(q)
    rot = tool_rotation(tray_axis_xy, grasp_rot)
    return [Stage("carry", at(tray_xy, HOVER_Z), rot, 0.0, 220, "reached"),
            Stage("lower", at(tray_xy, RELEASE_Z), rot, 0.0, 90, "reached"),
            Stage("release", at(tray_xy, RELEASE_Z), rot, RELEASE_OPENING, 120, "still"),
            Stage("retreat", at(tray_xy, HOVER_Z), rot, RELEASE_OPENING, 80, "count"),
            Stage("wait", at(tray_xy, HOVER_Z), rot, 1.0, 80, "count")]
