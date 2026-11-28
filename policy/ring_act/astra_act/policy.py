# Vendored from jooncodex's ring ACT candidate (team release jooncodex-ring-act-c3d42e5, source commit
# c3d42e5 on jooncodex/astra-act-ring), code/experiments/astra_act/policy.py. Code unchanged except import paths:
# experiments.astra_act.* -> relative (policy.ring_act.astra_act.*).
"""RC SDK entry point for the trained tray specialist, isolated from the teacher."""

import base64
import json
import os
from pathlib import Path

import numpy as np

from .student import Student


class TrayACTPolicy:
    def load(self):
        directory = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        config = json.loads((directory / "inference.json").read_text())
        self.student = Student(directory / "act.pt", **config)

    def act(self, obs):
        if obs["step"] == 0:
            frames = {}
            for group, prefix in (("images", ""), ("goal", "goal_")):
                for role in ("left", "right"):
                    buf = base64.b64decode(obs[group][role], validate=True)
                    frames[prefix + role] = np.frombuffer(buf, np.uint8)
            self.student.reset(frames, obs["instruction"])
        p = obs["proprio"]
        features = np.asarray(
            [
                *p["joint_pos"],
                *p["joint_vel"],
                p["gripper"],
                *p["ee_pos"],
                *p["ee_quat"],
                obs["step"] / 160,
            ],
            np.float32,
        )
        actions = []
        for _ in range(self.student.stride):
            row = self.student.act(features)
            actions.append(
                {
                    "type": "joint_delta",
                    "values": row[:6].tolist(),
                    "gripper": float(row[6]),
                }
            )
        return {"type": "action_chunk", "actions": actions}
