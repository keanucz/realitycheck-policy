# Vendored from jooncodex's team release jooncodex-lean-stack-da1ca2d, code/experiments/astra_act_pocket/lean_stack.py.
# Code unchanged except import paths: experiments.astra_act_ring.* -> policy.ring_act.astra_act_ring.*
# (byte-identical there), experiments.astra_act_pocket.* -> relative. policy.rc_v1.* resolves to the router's
# own policy/rc_v1.
"""Use the washer survey to locate bolts leaning against the fixture."""

import os
from pathlib import Path

import numpy as np
from policy.rc_v1.perception import PartEstimate

from .goal_stack_policy import GoalStackPolicy
from .lean_scan import BOLT_ID, FaceScan
from .registered_stack import RegisteredStackPolicy


class LeanStackPolicy(RegisteredStackPolicy):
    def load(self):
        super().load()
        self.face_scan = FaceScan(self.stack_vision.survey)
        weights = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        with np.load(weights / "face_scan.npz") as data:
            self.face_coef = data["w"]

    def _observe_stack(self, st, image, q):
        washer, seat = super()._observe_stack(st, image, q)
        size = st.goals[0]["seat_mm"]
        x, heads, tips, _ = self.face_scan.candidates(image, q, st.fixture, size)
        scores = x @ self.face_coef[(24, 30).index(size)]
        best = int(np.argmax(scores))
        if scores[best] > 0.65:
            st.goals[1]["face_estimate"] = heads[best], tips[best], float(scores[best])
        return washer, seat

    def _act(self, st, obs):
        if (
            st.gi == 1
            and hasattr(st, "stack_motion")
            and "face_estimate" not in st.goals[1]
        ):
            return GoalStackPolicy._act(self, st, obs)
        return super()._act(st, obs)

    def _choose(self, goal, views, cams, fixture):
        estimate = goal.get("face_estimate")
        if estimate is None:
            return super()._choose(goal, views, cams, fixture)
        head, tip, confidence = estimate
        part_id = BOLT_ID[goal["seat_mm"]]
        self.classical_notes = [f"wrist measured leaning {part_id}"]
        axis = (head - tip)[:2]
        return PartEstimate(
            part_id,
            (head[:2] + tip[:2]) / 2,
            axis / np.linalg.norm(axis),
            "wrist",
            confidence,
            head_known=True,
            pose="leaning",
            head_xyz=head,
            tip_xyz=tip,
            detector="stack_survey",
        )
