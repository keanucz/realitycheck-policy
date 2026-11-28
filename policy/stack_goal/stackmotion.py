# Port of jooncodex's StackPolicy at f215cd0 (team release jooncodex-goal-stack-f215cd0, code/experiments/
# astra_act_pocket/stackmotion.py). The stack path (_stack_size, _act) is copied unchanged except import paths.
# Two changes, both kept outside policy/rc_v1:
#   * the base class is the team's NataliePolicyV1 instead of Joon's CombinedPolicy: for a washer-then-bolt
#     instruction CombinedPolicy adds nothing (its own paths are ring, M36 nut, the public tray and fixture
#     tasks), so the stack behaviour is the same;
#   * the bundle ships a patched rc_v1/hidden_stack.py for the bolt step (M24/M30 bolts use the large-bolt
#     insertion plan). It is vendored as policy/stack_goal/hidden_stack.py and swapped in for rc_v1's
#     `hk` module only while this policy plans, so rc_v1's own stack episodes are unchanged.
"""Seat the first washer of an explicitly sized bolt-through-washer instruction."""

import base64
import os
from pathlib import Path

import cv2
import numpy as np

from ..rc_v1 import policy as rc_policy
from ..rc_v1.policy import NataliePolicyV1, parse_goals, supported
from ..rc_v1.strategy import Mover
from ..ring_act.astra_act_ring.motion import RingMotion
from ..stack_act.stackvision import StackVision
from . import hidden_stack as stack_hk


class StackPolicy(NataliePolicyV1):
    def load(self):
        super().load()
        self.stack_vision = StackVision(
            Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "stack_pose.npz"
        )

    def _stack_size(self, goals, obs):
        washer, bolt = goals
        size = washer.get("seat_mm")
        return size if size == bolt.get("seat_mm") else None

    def _base_act(self, st, obs):
        """NataliePolicyV1._act with the bundle's hidden_stack for the bolt-through-washer plan."""
        saved = rc_policy.hk
        rc_policy.hk = stack_hk
        try:
            return NataliePolicyV1._act(self, st, obs)
        finally:
            rc_policy.hk = saved

    def _act(self, st, obs):
        if st.phase == "plan":
            goals = [g for g in parse_goals(obs["instruction"]) if supported(g)]
            if (
                len(goals) == 2
                and goals[0]["shape"] == "washer"
                and goals[0]["seat"] == "hole"
                and goals[1]["shape"] == "bolt"
                and goals[1].get("on") == "washer"
                and (size := self._stack_size(goals, obs)) in (24, 30)
            ):
                for goal in goals:
                    goal["seat_mm"] = size
                st.goals = goals
                st.mover = Mover(self.kin)
                st.phase = "stack-survey"
        q = np.asarray(obs["proprio"]["joint_pos"])
        if st.phase == "stack-survey":
            survey = self.stack_vision.survey
            if np.max(np.abs(q - survey.pose)) > 0.006:
                delta = st.mover._safe(
                    q, np.clip(survey.pose - st.q_cmd, -0.035, 0.035), st.q_cmd
                )
                return {"type": "joint_delta", "values": delta.tolist(), "gripper": 1.0}
            jpeg = np.frombuffer(base64.b64decode(obs["images"]["wrist"]), np.uint8)
            pick, seat = self.stack_vision.predict(
                cv2.imdecode(jpeg, cv2.IMREAD_COLOR), q, st.goals[0]["seat_mm"]
            )
            st.stack_motion = RingMotion()
            st.stack_motion.reset(pick, seat, st.q_cmd)
            st.phase = "stack-seat"
        if st.phase == "stack-seat":
            motion = st.stack_motion
            if motion.i < len(motion.plan):
                delta, grip = motion.act(q)
                return {
                    "type": "joint_delta",
                    "values": delta.tolist(),
                    "gripper": float(grip),
                }
            self._next_goal(st)
        return self._base_act(st, obs)
