# Vendored from jooncodex's ring ACT candidate (team release jooncodex-ring-act-c3d42e5, source commit
# c3d42e5 on jooncodex/astra-act-ring), code/experiments/astra_act_ring/motion.py. Code unchanged except import paths:
# experiments.astra_act.* -> relative (policy.ring_act.astra_act.*).
"""Execute washer pick and release waypoints with the nominal arm and joint feedback."""

import mujoco
import numpy as np

from ..astra_act.limit import HOME, MotionLimit

BASE_Z = 0.187


class RingMotion:
    def __init__(self):
        self.arm = MotionLimit()

    def solve(self, world, initial):
        m, d, site = self.arm.model, self.arm.data, self.arm.site
        p = np.asarray(world) - [0, 0, BASE_Z]
        q = initial.copy()
        jp = np.zeros((3, m.nv))
        jr = np.zeros_like(jp)
        for _ in range(140):
            d.qpos[:6] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            r = d.site_xmat[site].reshape(3, 3)
            error = np.r_[
                p - d.site_xpos[site],
                0.5 * sum(np.cross(r[:, i], self.rot[:, i]) for i in range(3)),
            ]
            if np.linalg.norm(error) < 0.00015:
                break
            mujoco.mj_jacSite(m, d, jp, jr, site)
            j = np.vstack([jp[:, :6], jr[:, :6]])
            q += np.clip(
                j.T @ np.linalg.solve(j @ j.T + 0.0008 * np.eye(6), error), -0.18, 0.18
            )
        return q

    def reset(self, pick, tip, initial=None):
        self.q = HOME.copy() if initial is None else initial.copy()
        self.i = 0
        self.wait = 0
        a = self.arm
        a.data.qpos[:6] = HOME
        mujoco.mj_kinematics(a.model, a.data)
        y = a.data.site_xmat[a.site].reshape(3, 3)[:, 1].copy()
        y[2] = 0
        y /= np.linalg.norm(y)
        down = np.array([0.0, 0.0, -1.0])
        self.rot = np.stack([np.cross(y, down), y, down], axis=1)
        x, y = pick[:2]
        bx, by, bz = tip
        grasp = 0.119
        bx += 0.006
        drop = bz + 0.148
        points = [
            ([x, y, 0.245], 1, 3),
            ([x, y, grasp], 1, 6),
            ([x, y, grasp], 0, 18),
            ([x, y, 0.34], 0, 6),
            ([bx, by, 0.34], 0, 6),
            ([bx, by, drop], 0, 10),
            ([bx, by, drop], 1, 16),
            ([bx, by, 0.34], 1, 8),
        ]
        q = self.q.copy()
        self.plan = []
        for p, grip, dwell in points:
            q = self.solve(p, q)
            self.plan.append((q, grip, dwell))

    def act(self, q_now):
        if self.i == len(self.plan):
            return np.zeros(6), 1.0
        target, grip, dwell = self.plan[self.i]
        delta = self.arm.step(self.q - HOME, np.clip(target - self.q, -0.045, 0.045))
        self.q += delta
        if (
            np.max(np.abs(target - q_now)) < 0.018
            or np.max(np.abs(target - self.q)) < 0.001
        ):
            self.wait += 1
            if self.wait >= dwell:
                self.i += 1
                self.wait = 0
        return delta, grip
