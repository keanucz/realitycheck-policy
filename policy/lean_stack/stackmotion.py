# Vendored from jooncodex's team release jooncodex-lean-stack-da1ca2d, code/experiments/astra_act_pocket/stackmotion.py.
# Code unchanged except import paths: experiments.astra_act_ring.* -> policy.ring_act.astra_act_ring.*
# (byte-identical there), experiments.astra_act_pocket.* -> relative. policy.rc_v1.* resolves to the router's
# own policy/rc_v1.
"""Seat the first washer of an explicitly sized bolt-through-washer instruction."""

import base64
import os
from pathlib import Path

import cv2
import numpy as np
from policy.rc_v1.policy import parse_goals, supported
from policy.rc_v1.strategy import Mover

from ..ring_act.astra_act_ring.motion import RingMotion

from .combined import CombinedPolicy
from .stackvision import StackVision


class StackPolicy(CombinedPolicy):
    def load(self):
        super().load()
        self.stack_vision = StackVision(
            Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "stack_pose.npz"
        )

    def _stack_size(self, goals, obs):
        washer, bolt = goals
        size = washer.get("seat_mm")
        return size if size == bolt.get("seat_mm") else None

    def _observe_stack(self, st, image, q):
        return self.stack_vision.predict(image, q, st.goals[0]["seat_mm"])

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
            pick, seat = self._observe_stack(
                st, cv2.imdecode(jpeg, cv2.IMREAD_COLOR), q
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
