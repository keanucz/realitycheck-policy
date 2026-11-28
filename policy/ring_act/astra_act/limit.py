# Vendored from jooncodex's ring ACT candidate (team release jooncodex-ring-act-c3d42e5, source commit
# c3d42e5 on jooncodex/astra-act-ring), code/experiments/astra_act/limit.py. Code unchanged except import paths:
# experiments.astra_act.* -> relative (policy.ring_act.astra_act.*).
"""Apply the Astra teacher's Cartesian speed envelope using the nominal arm alone."""

from pathlib import Path

import mujoco
import numpy as np

HOME = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])


class MotionLimit:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(
            str(Path(__file__).parent / "assets" / "robot.xml")
        )
        self.data = mujoco.MjData(self.model)
        self.site = self.model.site("gripperframe").id
        self.elbow = self.model.body("forearm_link").id
        self.tool = self.model.body("tool0").id
        self.jac = np.zeros((3, self.model.nv))

    def step(self, prior, delta):
        self.data.qpos[:6] = HOME + prior + delta
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        speeds = []
        for jacobian, index in [
            (mujoco.mj_jacSite, self.site),
            (mujoco.mj_jacBody, self.elbow),
            (mujoco.mj_jacBody, self.tool),
        ]:
            jacobian(self.model, self.data, self.jac, None, index)
            speeds.append(np.linalg.norm(self.jac[:, :6] @ delta) * 20)
        return delta * min(1.0, 0.32 / max(1e-9, *speeds))
