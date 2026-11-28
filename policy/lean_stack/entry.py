# Vendored from jooncodex's team release jooncodex-lean-stack-da1ca2d, code/experiments/astra_act_pocket/entry.py.
# Code unchanged except import paths: experiments.astra_act_ring.* -> policy.ring_act.astra_act_ring.*
# (byte-identical there), experiments.astra_act_pocket.* -> relative. policy.rc_v1.* resolves to the router's
# own policy/rc_v1.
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
    size_mm = 36
    limit_first_bolt = False
    max_lead_speed = 0.17
    limited_stages = ("descend",)
    matches_goal = staticmethod(m36)

    def load(self):
        super().load()
        self.action_lock = Lock()
        self.prototype = PocketController(
            Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
            / f"m{self.size_mm}_pose.pt",
            self.size_mm,
        )

    def act(self, obs):
        with self.action_lock:
            return super().act(obs)

    def _act(self, st, obs):
        return self._pocket_step(st, obs, type(self), self.prototype)

    def _pocket_step(self, st, obs, settings, prototype):
        action = self._run_goal(st, obs, settings.matches_goal, prototype)
        if (
            (not settings.limit_first_bolt and not hasattr(st, "pocket"))
            or st.phase in ("pocket_seating", "hold")
            or st.gi >= len(st.goals)
            or st.goals[st.gi]["shape"] != "bolt"
        ):
            return action
        mover = st.mover
        if (
            getattr(st.target, "pose", None) != "lying"
            or mover is None
            or mover.done
            or mover.stages[mover.i].name not in settings.limited_stages
        ):
            return action
        # Limit the lead between commanded and measured joint positions near the fixture.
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
        if speed > settings.max_lead_speed:
            delta = q + (target - q) * settings.max_lead_speed / speed - st.q_cmd
            return {**action, "values": np.clip(delta, -0.05, 0.05).tolist()}
        return action

    def _run_goal(self, st, obs, matches_goal, prototype):
        if st.phase == "plan":
            goals = [g for g in parse_goals(obs.get("instruction", "")) if supported(g)]
            if any(matches_goal(g) for g in goals):
                if not any(g.get("ordered") for g in goals):
                    goals.sort(key=lambda g: not matches_goal(g))
                st.goals = goals
                st.mover = Mover(self.kin)
                st.phase = "look"
        if st.phase in ("look", "go_look") and matches_goal(st.goals[st.gi]):
            q = np.asarray(obs["proprio"]["joint_pos"])
            if st.phase == "go_look":
                action = st.mover.action(q, obs["proprio"]["gripper"], st.q_cmd)
                if action is not None:
                    return self._out(action)
            st.pocket = copy.copy(prototype)
            st.pocket.reset()
            st.pocket.command = st.q_cmd.copy()
            st.phase = "pocket_seating"
        if st.phase == "pocket_seating":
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


class PublicFixturePolicy(PocketPolicy):
    """Use the M30 model for the published two-part fixture task."""

    size_mm = 30

    @staticmethod
    def matches_goal(goal):
        return (
            goal["shape"] == "nut"
            and goal["seat"] == "pocket"
            and not goal.get("on")
            and goal.get("size_mm") in (None, 30)
            and goal.get("seat_mm") in (None, 30)
        )

    def _act(self, st, obs):
        if obs.get("task_id") == "bolt_and_nut_to_fixture":
            return super()._act(st, obs)
        return NataliePolicyV1._act(self, st, obs)


class GentlePublicFixturePolicy(PublicFixturePolicy):
    """Reduce approach speed for a lying bolt at contact height."""

    limit_first_bolt = True
    max_lead_speed = 0.10
    limited_stages = ("descend", "approach", "close", "pinch", "sink", "insert")
