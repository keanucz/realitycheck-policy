# Vendored from jooncodex's M36 pocket candidate (team release jooncodex-pocket-661671d, branch
# jooncodex/astra-act-pocket @661671d), code/experiments/astra_act_pocket/entry.py. Code unchanged except import
# paths: experiments.astra_act_ring.* -> policy.ring_act.astra_act_ring.* (byte-identical copies there).
"""Compose the learned M36 nut specialist with the team's normal goal sequence."""

import base64
import copy
import os
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from policy.rc_v1.policy import NataliePolicyV1, parse_goals, supported
from policy.rc_v1.strategy import Mover

from .controller import PocketController


def m36(goal):
    return (
        goal["shape"] == "nut"
        and goal["seat"] == "pocket"
        and (goal.get("size_mm") == 36 or goal.get("seat_mm") == 36)
        and goal.get("size_mm") in (None, 36)
        and goal.get("seat_mm") in (None, 36)
    )


class PocketPolicy(NataliePolicyV1):
    def load(self):
        super().load()
        self.action_lock = Lock()
        self.prototype = PocketController(
            Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "m36_pose.pt"
        )

    def act(self, obs):
        with self.action_lock:
            return super().act(obs)

    def _act(self, st, obs):
        action = self._run_goal(st, obs)
        if (
            not hasattr(st, "pocket")
            or st.phase in ("m36", "hold")
            or st.gi >= len(st.goals)
            or st.goals[st.gi]["shape"] != "bolt"
        ):
            return action
        mover = st.mover
        if (
            getattr(st.target, "pose", None) != "lying"
            or mover is None
            or mover.done
            or mover.stages[mover.i].name != "descend"
        ):
            return action
        # Limit command lead near the fixture during the bolt operation following a nut.
        q = np.asarray(obs["proprio"]["joint_pos"])
        self.kin.set_joints(q)
        if self.kin.grip_point(obs["proprio"]["gripper"])[2] >= 0.22:
            return action
        target = st.q_cmd + np.asarray(action["values"])
        jac = np.zeros((3, self.kin.model.nv))
        self.kin.mj.mj_jacBody(
            self.kin.model, self.kin.data, jac, None, self.kin.model.body("tool0").id
        )
        speed = np.linalg.norm(jac[:, :6] @ (target - q)) / 0.05
        if speed > 0.17:
            delta = q + (target - q) * 0.17 / speed - st.q_cmd
            return {**action, "values": np.clip(delta, -0.05, 0.05).tolist()}
        return action

    def _run_goal(self, st, obs):
        if st.phase == "plan":
            goals = [g for g in parse_goals(obs.get("instruction", "")) if supported(g)]
            if any(m36(g) for g in goals):
                if not any(g.get("ordered") for g in goals):
                    goals.sort(key=lambda g: not m36(g))
                st.goals = goals
                st.mover = Mover(self.kin)
                st.phase = "look"
        if st.phase in ("look", "go_look") and m36(st.goals[st.gi]):
            q = np.asarray(obs["proprio"]["joint_pos"])
            if st.phase == "go_look":
                action = st.mover.action(q, obs["proprio"]["gripper"], st.q_cmd)
                if action is not None:
                    return self._out(action)
            st.pocket = copy.copy(self.prototype)
            st.pocket.reset()
            st.pocket.command = st.q_cmd.copy()
            st.phase = "m36"
        if st.phase == "m36":
            q = np.asarray(obs["proprio"]["joint_pos"])

            def estimate():
                data = np.frombuffer(base64.b64decode(obs["images"]["wrist"]), np.uint8)
                return st.pocket.vision.predict(cv2.imdecode(data, cv2.IMREAD_COLOR), q)

            action = st.pocket.action(q, obs["proprio"]["gripper"], estimate)
            if st.pocket.phase == "done":
                self._next_goal(st)
            return {
                "type": "joint_delta",
                "values": action[0].tolist(),
                "gripper": float(action[1]),
            }
        return super()._act(st, obs)
