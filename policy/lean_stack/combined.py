# Vendored from jooncodex's team release jooncodex-lean-stack-da1ca2d, code/experiments/astra_act_pocket/combined.py.
# Code unchanged except import paths: experiments.astra_act_ring.* -> policy.ring_act.astra_act_ring.*
# (byte-identical there), experiments.astra_act_pocket.* -> relative. policy.rc_v1.* resolves to the router's
# own policy/rc_v1.
"""One offline entry for public fixture placement, explicit M36 pockets and washer ACT."""

import os
from pathlib import Path

from policy.rc_v1.policy import NataliePolicyV1

from ..ring_act.astra_act_ring.entry import RingACTPolicy
from ..ring_act.astra_act_ring.instruction import is_ring

from .controller import PocketController
from .entry import GentlePublicFixturePolicy, PocketPolicy


class CombinedPolicy(PocketPolicy):
    def load(self):
        super().load()
        weights = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        self.public_nut = PocketController(weights / "m30_pose.pt", 30)
        self.ring = RingACTPolicy()
        self.ring.load()

    def act(self, obs):
        if is_ring(obs["instruction"]):
            return self.ring.act(obs)
        with self.action_lock:
            action = NataliePolicyV1.act(self, obs)
            st = self.episodes[str(obs["episode_id"])]
            first_hold = getattr(st, "first_terminal_hold", None)
            if first_hold is not None and obs["step"] >= first_hold:
                return {"type": "action_chunk", "actions": [action] * 16}
            return action

    def _act(self, st, obs):
        if (
            obs["task_id"] == "bolt_to_tray"
            and st.phase == "place"
            and st.goals[st.gi]["shape"] == "washer"
            and not getattr(st, "tray_release_set", False)
        ):
            for stage in st.mover.stages:
                if stage.name in ("lower", "release"):
                    stage.target[2] = 0.14
                if stage.name == "release":
                    stage.gripper = 1.0
            st.tray_release_set = True
        if st.phase == "hold":
            if not hasattr(st, "first_terminal_hold"):
                st.first_terminal_hold = obs["step"]
            return self._hold()
        if obs["task_id"] == "bolt_and_nut_to_fixture":
            return self._pocket_step(
                st, obs, GentlePublicFixturePolicy, self.public_nut
            )
        return super()._act(st, obs)
