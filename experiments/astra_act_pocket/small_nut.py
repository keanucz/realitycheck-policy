"""Direct explicitly identified M24 nuts to their matching pocket."""
import os
from pathlib import Path

from policy.rc_v1.policy import parse_goals

from .controller import PocketController
from .entry import GentlePublicFixturePolicy
from .stand_pose import StandPosePolicy


class SmallNutSettings(GentlePublicFixturePolicy):
    @staticmethod
    def matches_goal(goal):
        sizes = {size for size in (goal.get("seat_mm"), goal.get("size_mm")) if size is not None}
        return (
            goal["shape"] == "nut"
            and goal["seat"] == "pocket"
            and sizes == {24}
            and not any(goal.get(key) for key in ("on", "near", "size", "seat_size"))
        )


class SmallNutPolicy(StandPosePolicy):
    def load(self):
        super().load()
        self.m24 = PocketController(Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "m24_pose.pt", 24)

    def _act(self, st, obs):
        if st.phase == "plan":
            goals = parse_goals(obs["instruction"])
            st.wrist_m24 = any(SmallNutSettings.matches_goal(g) for g in goals)
        if st.phase != "hold" and getattr(st, "wrist_m24", False):
            return self._pocket_step(st, obs, SmallNutSettings, self.m24)
        return super()._act(st, obs)
