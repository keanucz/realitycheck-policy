# Vendored from jooncodex's team release jooncodex-lean-stack-da1ca2d, code/experiments/astra_act_pocket/goal_stack_policy.py.
# Code unchanged except import paths: experiments.astra_act_ring.* -> policy.ring_act.astra_act_ring.*
# (byte-identical there), experiments.astra_act_pocket.* -> relative. policy.rc_v1.* resolves to the router's
# own policy/rc_v1.
"""Resolve the target of a matching-bore stack before starting washer placement."""

import os
from pathlib import Path

from .stack_goal import StackGoal
from .stackmotion import StackPolicy


class GoalStackPolicy(StackPolicy):
    def load(self):
        super().load()
        root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        self.goal_bore = StackGoal(root / "stack_goal.npz")

    def _stack_size(self, goals, obs):
        washer, bolt = goals
        sizes = {
            value
            for value in (
                washer.get("seat_mm"),
                bolt.get("seat_mm"),
                bolt.get("size_mm"),
            )
            if value is not None
        }
        if len(sizes) > 1:
            return None
        size = next(iter(sizes)) if sizes else self.goal_bore.predict(obs["goal"])
        if size in (24, 30) and not bolt.get("size") and not bolt.get("near"):
            bolt["size_mm"] = size
        return size
