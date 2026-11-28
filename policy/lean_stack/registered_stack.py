# Vendored from jooncodex's team release jooncodex-lean-stack-da1ca2d, code/experiments/astra_act_pocket/registered_stack.py.
# Code unchanged except import paths: experiments.astra_act_ring.* -> policy.ring_act.astra_act_ring.*
# (byte-identical there), experiments.astra_act_pocket.* -> relative. policy.rc_v1.* resolves to the router's
# own policy/rc_v1.
"""Register the fixture at washer pickup and reuse that pose during bolt insertion."""

import numpy as np
from policy.rc_v1.geometry import fit_fixture_pose, keypoint_local3

from .entry import GentlePublicFixturePolicy
from .goal_stack_policy import GoalStackPolicy


class RegisteredStackPolicy(GoalStackPolicy):
    def _observe_stack(self, st, image, q):
        bores = self.stack_vision.bore_positions(image, q)
        local = np.stack(
            [keypoint_local3(name)[:2] for name in ("bore_m24", "bore_m30")]
        )
        st.fixture = fit_fixture_pose(local, bores)
        size = st.goals[0]["seat_mm"]
        washer = self.stack_vision.washer_position(image, q)
        return washer, np.r_[bores[(24, 30).index(size)], 0.115]

    def _act(self, st, obs):
        if hasattr(st, "stack_motion") and st.gi == 1 and st.phase != "hold":
            return self._pocket_step(
                st, obs, GentlePublicFixturePolicy, self.public_nut
            )
        return super()._act(st, obs)
