"""The arm as a kinematic twin built from assets/robot.xml (the engine's own robot, meshes removed).

Forward kinematics, the wrist camera's exact pose, the finger-pad grip point and one damped
least-squares IK step. The IK step, grip point and finger-reach calibration follow Keanu's PR #7
executor (experiments/pixel_pick/pixel_pick.py), rebuilt on the exported model so a judged policy does
not need rc_engine. All positions returned are in the engine's world frame (base + [0, 0, BASE_Z]).
"""
from __future__ import annotations

import numpy as np

from .geometry import ASSETS, BASE_Z, CELL, Camera

MAX_JOINT_STEP = 0.04   # rad per 50 ms step, under the engine's 0.05 clamp
IK_GAIN = 0.5
IK_DAMPING = 3e-4
MAX_POS_ERROR = 0.06    # metres of position error fed to one IK step
OFFSET = np.array([0.0, 0.0, BASE_Z])


class Kinematics:
    def __init__(self) -> None:
        import mujoco
        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(ASSETS / "robot.xml"))
        self.data = mujoco.MjData(self.model)
        self.site = self.model.site(CELL["gripperframe"]).id
        self.body = int(self.model.site_bodyid[self.site])
        self.pads = [self.model.geom(f"gripper/{side}_pad1").id for side in ("left", "right")]
        self.camera = self.model.camera(CELL["wrist_camera"]).id
        g = CELL["gripper"]
        self.g = g
        self.reach_openings, self.reach_offsets = self._finger_reach()
        self.set_joints(np.asarray(CELL["home_q"]))

    # ------------------------------------------------------------------ calibration
    def _finger_reach(self) -> tuple[np.ndarray, np.ndarray]:
        """Pad travel along the tool's approach axis as the gripper closes (closed once in free air)."""
        mj, m, g = self.mj, self.model, self.g
        d = mj.MjData(m)
        d.qpos[:6] = CELL["home_q"]
        if m.nu >= 6:
            d.ctrl[:6] = CELL["home_q"]
        d.ctrl[g["actuator"]] = g["grip_open_ctrl"]
        for _ in range(200):
            mj.mj_step(m, d)

        def sample():
            opening = (d.qpos[g["qadr"]] - g["grip_closed_q"]) / (g["grip_open_q"] - g["grip_closed_q"])
            rot = d.site_xmat[self.site].reshape(3, 3)
            return float(np.clip(opening, 0, 1)), float(rot[:, 2] @ (d.geom_xpos[self.pads].mean(0) - d.site_xpos[self.site]))

        _, open_reach = sample()
        samples = [(1.0, 0.0)]
        d.ctrl[g["actuator"]] = g["grip_closed_ctrl"]
        for step in range(3000):
            mj.mj_step(m, d)
            if step % 10 == 0:
                o, r = sample()
                samples.append((o, r - open_reach))
        samples.sort()
        o, r = (np.array(c) for c in zip(*samples))
        return o, r

    def finger_reach(self, opening: float) -> float:
        return float(np.interp(opening, self.reach_openings, self.reach_offsets))

    # ------------------------------------------------------------------ kinematics
    def set_joints(self, q) -> None:
        self.data.qpos[:6] = q
        self.mj.mj_forward(self.model, self.data)

    def rotation(self) -> np.ndarray:
        return self.data.site_xmat[self.site].reshape(3, 3).copy()

    def grip_point(self, opening: float = 1.0) -> np.ndarray:
        """Middle of the two finger pads at this opening (world): the point the IK moves."""
        return self.data.geom_xpos[self.pads].mean(0) + self.rotation()[:, 2] * self.finger_reach(opening) + OFFSET

    def pad_half_height(self) -> float:
        return float(np.mean([np.abs(self.data.geom_xmat[p].reshape(3, 3)[2]) @ self.model.geom_size[p]
                              for p in self.pads]))

    def wrist_camera(self, q=None) -> Camera:
        """The wrist camera's exact pose (it is bolted to the arm, so joints give it exactly)."""
        if q is not None:
            self.set_joints(q)
        c = self.camera
        return Camera(self.data.cam_xpos[c] + OFFSET, self.data.cam_xmat[c], float(self.model.cam_fovy[c]))

    def step_towards(self, q, opening: float, target, rot_target) -> tuple[np.ndarray, float, float]:
        """One damped least-squares step of the grip point towards `target` (world) and the tool frame
        towards `rot_target`. Returns (joint deltas, metres to go, radians to turn)."""
        mj, m = self.mj, self.model
        self.set_joints(q)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        point = self.grip_point(opening)
        mj.mj_jac(m, self.data, jp, jr, point - OFFSET, self.body)
        err = np.asarray(target, float) - point
        dist = float(np.linalg.norm(err))
        if dist > MAX_POS_ERROR:
            err *= MAX_POS_ERROR / dist
        cur = self.rotation()
        rerr = 0.5 * sum(np.cross(cur[:, i], np.asarray(rot_target)[:, i]) for i in range(3))
        J = np.vstack((jp[:, :6], jr[:, :6]))
        upd = np.linalg.solve(J.T @ J + IK_DAMPING * np.eye(6), J.T @ np.concatenate((err, rerr)))
        return np.clip(IK_GAIN * upd, -MAX_JOINT_STEP, MAX_JOINT_STEP), dist, float(np.linalg.norm(rerr))
