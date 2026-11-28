# Vendored from jooncodex's ring ACT candidate (team release jooncodex-ring-act-c3d42e5, source commit
# c3d42e5 on jooncodex/astra-act-ring), code/experiments/astra_act_ring/survey.py. Code unchanged except import paths:
# experiments.astra_act.* -> relative (policy.ring_act.astra_act.*). survey.py: record() (training only) guards its
# rc_engine / scenes imports with try/except ImportError.
"""A repeatable wrist-camera view and pinhole projection for millimetre-scale targets."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from ..astra_act.limit import HOME

from .motion import BASE_Z, RingMotion


class Survey:
    def __init__(self):
        self.motion = RingMotion()
        self.arm = self.motion.arm
        self.camera = self.arm.model.camera("wrist").id
        self.f = 180 / np.tan(np.deg2rad(self.arm.model.cam_fovy[self.camera] / 2))
        self.arm.data.qpos[:6] = HOME
        mujoco.mj_kinematics(self.arm.model, self.arm.data)
        y = self.arm.data.site_xmat[self.arm.site].reshape(3, 3)[:, 1].copy()
        y[2] = 0.0
        y /= np.linalg.norm(y)
        z = np.array([0.0, 0.0, -1.0])
        self.motion.rot = np.stack([np.cross(y, z), y, z], axis=1)
        dest = np.array([0.72, -0.32, 0.56])
        q = HOME.copy()
        for _ in range(4):
            q = self.motion.solve(dest, q)
            center = self.xy(q, [319.5, 179.5], 0.04)
            dest[:2] += np.array([0.73, -0.31]) - center
        self.pose = q

    def camera_pose(self, q):
        a = self.arm
        a.data.qpos[:6] = q
        mujoco.mj_kinematics(a.model, a.data)
        mujoco.mj_comPos(a.model, a.data)
        mujoco.mj_camlight(a.model, a.data)
        return a.data.cam_xpos[self.camera] + [0, 0, BASE_Z], a.data.cam_xmat[
            self.camera
        ].reshape(3, 3)

    def xy(self, q, px, height):
        eye, rot = self.camera_pose(q)
        u, v = px
        ray = rot @ [(u - 319.5) / self.f, (179.5 - v) / self.f, -1.0]
        return (eye + ray * ((height - eye[2]) / ray[2]))[:2]

    def pixel(self, q, xyz):
        eye, rot = self.camera_pose(q)
        a = rot.T @ (xyz - eye)
        return [319.5 - self.f * a[0] / a[2], 179.5 + self.f * a[1] / a[2]]


def record(args):
    import base64

    try:  # training-data recorder only: rc_engine and scenes.py are not in the judged image (router note)
        from rc_engine.schema import _jpeg_b64

        from .scenes import env_for
    except ImportError as exc:
        raise RuntimeError("Survey record() needs rc_engine and scenes.py (training only)") from exc

    env = env_for(args.task)
    camera = Survey()
    args.directory.mkdir(parents=True, exist_ok=True)
    try:
        for seed in range(args.start, args.start + args.count):
            env.reset(seed)
            goal = env.task.goals[0]
            pick = env.part_pose(goal.part)[0].copy()
            tip = env.bolt_points(goal.on)["tip"].copy()
            # Render supervised training images on scratch data. The tested student
            # moves to the view with real bounded commands before acquiring its JPEG.
            data = mujoco.MjData(env.model)
            data.qpos[:] = env.data.qpos
            rng = np.random.default_rng(seed)
            q = camera.pose + rng.uniform(-0.004, 0.004, 6)
            data.qpos[:6] = q
            mujoco.mj_forward(env.model, data)
            rgb = env._grab(data, "wrist", (640, 360))
            encoded = np.frombuffer(base64.b64decode(_jpeg_b64(rgb, 90)), np.uint8)
            px = np.array([camera.pixel(q, t) for t in (pick, tip)])
            np.savez(
                args.directory / f"{args.task}-{seed}.npz",
                jpeg=encoded,
                px=px,
                pick=pick,
                tip=tip,
                q=q,
            )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("task")
    p.add_argument("start", type=int)
    p.add_argument("count", type=int)
    record(p.parse_args())
