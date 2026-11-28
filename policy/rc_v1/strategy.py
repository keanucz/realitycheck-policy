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
FLANGE_SPEED_CAP = 0.45          # m/s implied by the command lead; the stop is 0.6 m/s on any 5 ms substep
J1_RANGE = (math.radians(-258 + 6), math.radians(-78 - 6))
J3_RANGE = (math.radians(-160 + 8), math.radians(-30 - 8))
# Safety box on every UR joint origin, robot base frame (contestants/SAFETY.md), with a 2 cm margin.
BOX_LO = np.array([-0.50, -0.60, -0.20]) + 0.02
BOX_HI = np.array([0.95, 0.45, np.inf]) - np.array([0.02, 0.02, 0.0])
BOX_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link", "tool0")
REACHED = 0.004                  # metres
TURNED = 0.05                    # radians
GRIPPER_STILL = 0.002
GRIPPER_STILL_STEPS = 4
TABLE_CLEARANCE = 0.003
HOVER_Z = 0.16
RELEASE_Z = 0.07
RELEASE_OPENING = 0.4
RELEASE_MARGIN = 0.15            # the tray release opens at least this far past the held opening (a 60 mm washer
                                 # is held at ~0.43: opening to 0.4 kept it in the hand until the final wait stage)
STALL_RELEASE = 0.03             # lowering that ends this close to its target lets go anyway
STALL_STEPS = 10                 # a stall-tolerant stage that gains under STALL_GAIN in this many steps has stalled
STALL_GAIN = 0.0008


@dataclass
class Stage:
    """One motion stage. `target` and `rotation` may be callables f(kin, q, log) -> value, resolved when
    the stage starts, so a stage can depend on where the previous one ended (log: finished stages, each
    {stage, steps, mm_to_go, end, grip_point}). The runner applies the speed and joint safety."""
    name: str
    target: object               # world grip-point target (xyz) or callable
    rotation: object             # tool frame target (3x3) or callable
    gripper: float               # 1 open .. 0 closed
    limit: int                   # most steps
    ends_on: str                 # "reached" | "still" | "count"
    stall_ok: bool = False       # a "reached" stage that stalls within STALL_RELEASE ends "stalled-release" and the plan goes on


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
        self.box_ids = [kin.model.body(n).id for n in BOX_BODIES]
        self.after_lift = None   # optional callable(opening) -> bool: False drops the rest (empty grasp)
        self.stall_from = None   # (step, metres to go) a stall-tolerant stage is measured from
        self.box_holds = 0

    def load(self, stages: list[Stage]) -> None:
        self.stages, self.i, self.steps, self.still, self.last_opening = list(stages), 0, 0, 0, None
        self.stall_from = None

    @property
    def done(self) -> bool:
        return self.i >= len(self.stages)

    def _finish(self, distance: float, why: str) -> None:
        st = self.stages[self.i]
        if st.name == "lift" and self.after_lift is not None and not self.after_lift(self.last_opening or 1.0):
            self.log.append({"stage": "lift", "steps": self.steps, "end": "empty-grasp"})
            self.stages = self.stages[: self.i]            # nothing in the hand: stop this plan
            return
        self.log.append({"stage": st.name, "steps": self.steps, "mm_to_go": round(distance * 1000, 1), "end": why,
                         "grip_point": [round(float(v), 4) for v in self.kin.grip_point(self.last_opening or 1.0)]})
        self.i += 1
        self.steps, self.still, self.last_opening = 0, 0, None
        self.stall_from = None

    def _safe(self, q: np.ndarray, dq: np.ndarray, q_cmd: np.ndarray | None) -> np.ndarray:
        """Bound the flange speed implied by the whole command, not just this step's delta.

        The engine's commanded target is HOME plus every delta sent. If the arm is blocked (a part pressed
        on the table), deltas pile up in the command and the arm snaps to it when it frees: a speed stop.
        So the next command may lead the measured joints by at most what keeps the flange under the cap."""
        kin = self.kin
        base = q if q_cmd is None else q_cmd
        nxt = base + dq
        nxt[0] = np.clip(nxt[0], *J1_RANGE)
        nxt[2] = np.clip(nxt[2], *J3_RANGE)
        kin.set_joints(q)
        jp = np.zeros((3, kin.model.nv))
        kin.mj.mj_jacBody(kin.model, kin.data, jp, None, self.flange)
        lead = nxt - q                                   # where the servo will drive the arm next
        speed = float(np.linalg.norm(jp[:, :6] @ lead)) / CONTROL_DT
        if speed > FLANGE_SPEED_CAP:
            lead = lead * (FLANGE_SPEED_CAP / speed)
        nxt = q + lead
        dq_out = np.clip(nxt - base, -0.05, 0.05)
        # Never command a pose with a joint origin outside the safety box: shrink the step, else hold.
        for scale in (1.0, 0.5, 0.25, 0.0):
            cand = base + scale * dq_out
            kin.set_joints(cand)
            pos = kin.data.xpos[self.box_ids]          # robot model frame = base frame
            if np.all(pos >= BOX_LO) and np.all(pos <= BOX_HI):
                if scale < 1.0:
                    self.box_holds += 1
                return scale * dq_out
        self.box_holds += 1
        return np.zeros(6)

    def action(self, q, opening: float, q_cmd=None) -> tuple[np.ndarray, float] | None:
        """Joint deltas and gripper target for this step, or None when every stage is finished.
        `q_cmd` is the engine's commanded target (HOME + every delta sent), tracked by the caller."""
        q = np.asarray(q, float)
        q_cmd = None if q_cmd is None else np.asarray(q_cmd, float)
        while not self.done:
            st = self.stages[self.i]
            if self.steps == 0:  # resolve lazily computed targets when the stage starts
                if callable(st.target):
                    st.target = np.asarray(st.target(self.kin, q, self.log), float)
                if callable(st.rotation):
                    st.rotation = np.asarray(st.rotation(self.kin, q, self.log), float)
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
            tolerant = getattr(st, "stall_ok", False)   # bolt_strategies has its own Stage without the field
            stall_ok = st.name == "lower" or tolerant
            if tolerant and st.ends_on == "reached" and dist < STALL_RELEASE:
                # Blocked just short of the target (a bolt tip on the bore's rim): stop pushing and go on.
                if self.stall_from is None or self.stall_from[1] - dist > STALL_GAIN:
                    self.stall_from = (self.steps, dist)
                elif self.steps - self.stall_from[0] >= STALL_STEPS:
                    self._finish(dist, "stalled-release")
                    continue
            if self.steps >= st.limit:
                if st.ends_on == "reached" and not (stall_ok and dist < STALL_RELEASE):
                    self._finish(dist, "timeout")
                    self.stages = self.stages[: self.i]  # stop: acting on from a wrong pose does harm
                    return None
                self._finish(dist, "stalled-release" if stall_ok else "count")
                continue
            self.steps += 1
            return self._safe(q, dq, q_cmd), st.gripper
        return None


def pick_stages(kin: Kinematics, q, pinch_xy, axis_xy) -> list[Stage]:
    kin.set_joints(q)
    rot = tool_rotation(axis_xy, kin.rotation())
    grasp_z = TABLE_CLEARANCE + kin.pad_half_height()
    return [Stage("approach", at(pinch_xy, HOVER_Z), rot, 1.0, 200, "reached"),
            Stage("descend", at(pinch_xy, grasp_z), rot, 1.0, 110, "reached"),
            Stage("close", at(pinch_xy, grasp_z), rot, 0.0, 120, "still"),
            Stage("lift", at(pinch_xy, HOVER_Z), rot, 0.0, 90, "reached")]


def place_in_tray_stages(kin: Kinematics, q, grasp_rot: np.ndarray, tray_xy, tray_axis_xy,
                         held_opening: float | None = None) -> list[Stage]:
    kin.set_joints(q)
    rot = tool_rotation(tray_axis_xy, grasp_rot)
    release = RELEASE_OPENING if held_opening is None else min(1.0, max(RELEASE_OPENING, held_opening + RELEASE_MARGIN))
    return [Stage("carry", at(tray_xy, HOVER_Z), rot, 0.0, 220, "reached"),
            Stage("lower", at(tray_xy, RELEASE_Z), rot, 0.0, 90, "reached"),
            Stage("release", at(tray_xy, RELEASE_Z), rot, release, 120, "still"),
            Stage("retreat", at(tray_xy, HOVER_Z), rot, release, 80, "count"),
            Stage("wait", at(tray_xy, HOVER_Z), rot, 1.0, 80, "count")]
