# Vendored from jooncodex's ring ACT candidate (team release jooncodex-ring-act-c3d42e5, source commit
# c3d42e5 on jooncodex/astra-act-ring), code/experiments/astra_act/student.py. Code unchanged except import paths:
# experiments.astra_act.* -> relative (policy.ring_act.astra_act.*).
"""Offline ACT inference using reset camera images, instruction, and current robot state."""

import numpy as np
import torch

from .limit import MotionLimit
from .model import ACT, clock_features
from .vision import visual_features


class Student:
    def __init__(self, checkpoint, stride=4, cap=0.024, gain=0.6, guard=True):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.limit = MotionLimit() if guard else None
        self.clock = ck.get("clock", False)
        self.relative = ck.get("relative", False)
        self.norm = ck["norm"]
        self.mean, self.std = ck["target_mean"], ck["target_std"]
        self.net = ACT(*(len(m) for m, _ in self.norm))
        self.net.load_state_dict(ck["weights"])
        self.net.eval()
        self.stride, self.cap, self.gain = stride, cap, gain

    def reset(self, frames, instruction):
        self.visual = self.normalize(visual_features(frames, instruction), 1)
        self.commanded = np.zeros(6, np.float32)
        self.queue = []
        self.ticks = 0
        self.last_grip = 1.0

    def normalize(self, x, index):
        mean, std = self.norm[index]
        return ((torch.as_tensor(x) - mean) / std).clamp(-8, 8).reshape(1, -1)

    @torch.inference_mode()
    def predict(self, state, anchor=None):
        if self.clock:
            state = clock_features(torch.as_tensor(state))
        pred, _ = self.net(self.normalize(state, 0), self.visual)
        joints = pred[0, :, :6] * self.std + self.mean
        if self.relative:
            base = self.commanded if anchor is None else anchor
            joints = joints * torch.arange(1, len(joints) + 1)[
                :, None
            ] + torch.as_tensor(base)
        grip = (pred[0, :, 6] >= 0).float()
        return torch.column_stack((joints, grip)).numpy()

    def act(self, state):
        self.ticks += 1
        # The longest successful clean demonstration was 203 steps. Beyond the
        # demonstrated window keep the last command while the judge scores the scene.
        if self.limit and self.ticks > 256:
            return np.r_[np.zeros(6), self.last_grip]
        if not self.queue:
            self.queue = list(self.predict(state)[: self.stride])
        point = self.queue.pop(0)
        delta = np.clip((point[:6] - self.commanded) * self.gain, -self.cap, self.cap)
        if self.limit:
            delta = self.limit.step(self.commanded, delta)
        self.last_grip = point[6]
        self.commanded += delta
        return np.r_[delta, point[6]]
