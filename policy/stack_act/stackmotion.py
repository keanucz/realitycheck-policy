# Port of jooncodex's StackPolicy (team release jooncodex-stack-83e402b, code/experiments/astra_act_pocket/
# stackmotion.py). The stack path (_act below) is copied unchanged except import paths. The one change: the
# base class is the team's NataliePolicyV1 instead of Joon's CombinedPolicy. For a washer-then-bolt
# instruction CombinedPolicy adds nothing of its own (its extra paths are ring, M36 nut, the public tray and
# fixture tasks, none of which a stack instruction reaches), so the stack behaviour is the same. The bolt goal
# after the washer runs on whichever policy/rc_v1 this router ships.
"""Seat the first washer of an explicitly sized bolt-through-washer instruction."""

import base64
import os
from pathlib import Path

import cv2
import numpy as np

from ..rc_v1.policy import NataliePolicyV1, parse_goals, supported
from ..rc_v1.strategy import Mover
from ..ring_act.astra_act_ring.motion import RingMotion
from .stackvision import StackVision


class StackPolicy(NataliePolicyV1):
    def load(self):
        super().load()
        self.stack_vision = StackVision(
            Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "stack_pose.npz"
        )

    def _act(self, st, obs):
        if st.phase == "plan":
            goals = [g for g in parse_goals(obs["instruction"]) if supported(g)]
            if (
                len(goals) == 2
                and goals[0]["shape"] == "washer"
                and goals[0]["seat"] == "hole"
                and goals[1]["shape"] == "bolt"
                and goals[1].get("on") == "washer"
                and goals[0].get("seat_mm") in (24, 30)
                and goals[0].get("seat_mm") == goals[1].get("seat_mm")
            ):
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
        return super()._act(st, obs)
