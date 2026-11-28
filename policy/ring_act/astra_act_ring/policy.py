# Vendored from jooncodex's ring ACT candidate (team release jooncodex-ring-act-c3d42e5, source commit
# c3d42e5 on jooncodex/astra-act-ring), code/experiments/astra_act_ring/policy.py. Code unchanged except import paths:
# experiments.astra_act.* -> relative (policy.ring_act.astra_act.*).
"""Route washer-on-standing-bolt instructions to a learned wrist-guided specialist."""

import base64
import os
from pathlib import Path

import numpy as np

from ..astra_act.limit import HOME
from ..astra_act.policy import TrayACTPolicy

from .fit import Predictor
from .instruction import bolt_size, is_ring
from .motion import RingMotion
from .refine import Refiner, gray
from .size import descriptors
from .survey import Survey


class RoutedACT:
    def make_fallback(self):
        return TrayACTPolicy()

    def load(self):
        self.tray = self.make_fallback()
        self.tray.load()
        path = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        self.coarse = Predictor(path / "landmarks.npz")
        self.refiner = Refiner(path / "wrist.pt")
        self.size = dict(np.load(path / "size.npz"))
        self.survey = Survey()
        self.motion = RingMotion()

    def install_motion(self):
        self.motion.reset(self.pred[:2], self.pred[2:], self.q)

    def act(self, obs):
        if not is_ring(obs["instruction"]):
            return self.tray.act(obs)
        q = np.asarray(obs["proprio"]["joint_pos"])
        if obs["step"] == 0:
            frames = {
                p + view: np.frombuffer(base64.b64decode(obs[group][view]), np.uint8)
                for group, p in (("images", ""), ("goal", "goal_"))
                for view in ("left", "right", "wrist")
            }
            self.pred = self.coarse.predict(frames, obs["instruction"])
            self.q = HOME.copy()
            self.moving = False
        if (
            not self.moving
            and obs["step"] >= 24
            and (np.max(np.abs(q - self.survey.pose)) < 0.007 or obs["step"] >= 90)
        ):
            jpeg = np.frombuffer(base64.b64decode(obs["images"]["wrist"]), np.uint8)
            im = gray(jpeg)
            size = bolt_size(obs["instruction"])
            if size is not None:
                self.pred[-1] = 0.1187 if size == 30 else 0.08494
            else:
                info = descriptors(self.refiner, self.survey, im, q, self.pred[2:4])
                large = (np.r_[1, info - self.size["center"]] @ self.size["w"]) > 0
                self.pred[-1] = 0.1187 if large else 0.08494
            large = self.pred[-1] > 0.10
            source = np.r_[self.pred[:2], 0.0025]
            prior = [self.survey.pixel(q, xyz) for xyz in (source, self.pred[2:])]
            px = self.refiner.predict(im, prior, large)
            xyz = [
                self.survey.xy(q, u, h) for u, h in zip(px, [source[2], self.pred[-1]])
            ]
            self.pred = np.r_[xyz[0], xyz[1], self.pred[-1]]
            self.install_motion()
            self.moving = True
        actions = []
        # Read new measured joints every four ticks. The motion generator maintains
        # the actual previous commanded target across chunk boundaries.
        for _ in range(4):
            if self.moving:
                dq, grip = self.motion.act(q)
            else:
                dq = self.survey.arm.step(
                    self.q - HOME, np.clip(self.survey.pose - self.q, -0.035, 0.035)
                )
                self.q += dq
                grip = 1.0
            actions.append(
                {"type": "joint_delta", "values": dq.tolist(), "gripper": grip}
            )
        return {"type": "action_chunk", "actions": actions}


class RoutedWaypointACT(RoutedACT):
    def load(self):
        from .chunks import WaypointACT

        super().load()
        self.waypoints = WaypointACT(
            Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "ring_act.pt"
        )

    def install_motion(self):
        release = self.pred.copy()
        if release[-1] < 0.10:
            # A small eccentric release keeps the washer on the M24 bearing face.
            release[2] += 0.0025
        self.waypoints.install(self.motion, release, self.q)
