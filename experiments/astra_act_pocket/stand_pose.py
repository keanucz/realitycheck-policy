"""Use a calibrated wrist silhouette to recognise a bolt already standing on its head."""

import numpy as np

from .lean_stack import LeanStackPolicy


class StandPosePolicy(LeanStackPolicy):
    def _choose(self, goal, views, cams, fixture):
        target = super()._choose(goal, views, cams, fixture)
        if (
            target is None
            or target.part_id != "bolt_m16x50"
            or fixture is None
            or goal.get("shape") != "bolt"
            or goal.get("seat") != "tray"
            or goal.get("pose") != "standing"
        ):
            return target

        estimates = self.perc.classical_parts(views, cams, fixture, order=("wrist",))
        upright = [
            est
            for est in estimates
            if est.part_id == target.part_id
            and est.pose == "standing"
            and est.conf >= 0.65
            and not est.truncated
            and np.linalg.norm(est.xy - target.xy) <= 0.055
        ]
        if not upright:
            return target
        best = min(upright, key=lambda est: np.linalg.norm(est.xy - target.xy))
        self.classical_notes.append(f"wrist silhouette found upright {best.part_id}")
        return best

    def _act(self, st, obs):
        if (
            st.phase == "place"
            and st.gi < len(st.goals)
            and st.goals[st.gi].get("pose") == "standing"
            and getattr(st.target, "part_id", None) == "bolt_m16x50"
            and st.target.pose == "standing"
            and st.mover.i == 0
            and st.mover.steps == 0
        ):
            # A short bolt leaves the gripper close to the tray rim. Let the
            # vertical bolt settle from above the rim and withdraw upwards.
            for stage in st.mover.stages:
                if stage.name in ("lower", "lower-settle"):
                    stage.target = stage.target + np.array([0.0, 0.0, 0.044])
                if stage.name == "lower-settle":
                    stage.limit = 20
        return super()._act(st, obs)
