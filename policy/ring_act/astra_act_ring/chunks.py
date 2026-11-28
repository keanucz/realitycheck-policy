# Vendored from jooncodex's ring ACT candidate (team release jooncodex-ring-act-c3d42e5, source commit
# c3d42e5 on jooncodex/astra-act-ring), code/experiments/astra_act_ring/chunks.py. Code unchanged except import paths:
# experiments.astra_act.* -> relative (policy.ring_act.astra_act.*).
"""Distill the teacher's eight successive arm-and-gripper waypoints into an ACT student."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..astra_act.model import ACT

from .motion import RingMotion
from .survey import Survey

DWELL = (3, 6, 18, 6, 6, 10, 16, 8)


def network():
    net = ACT(2, 3)
    net.queries = nn.Parameter(net.queries[: len(DWELL)].detach().clone())
    return net


def basis(x):
    # Low-order position features handle smooth variations in arm geometry.
    # ACT predicts the remaining joint offsets and the gripper sequence.
    i, j = torch.triu_indices(5, 5)
    return torch.cat([torch.ones_like(x[:, :1]), x, x[:, i] * x[:, j]], 1)


class WaypointACT:
    def __init__(self, path):
        self.ck = torch.load(path, weights_only=True, map_location="cpu")
        self.net = network()
        self.net.load_state_dict(self.ck["weights"])
        self.net.eval()

    @torch.inference_mode()
    def install(self, motion, xyz, initial):
        c = self.ck
        x = (torch.as_tensor(xyz, dtype=torch.float32)[None] - c["mean"]) / c["scale"]
        base = (basis(x) @ c["base"]).reshape(1, 8, 6)
        out, _ = self.net(x[:, :2], x[:, 2:])
        q = (base + out[:, :, :6] * c["rescale"])[0].numpy()
        grips = (out[0, :, 6] > 0).numpy().astype(float)
        motion.q = initial.copy()
        motion.i = motion.wait = 0
        motion.plan = list(zip(q, grips, DWELL))


def examples(folder, augment):
    rng = np.random.default_rng(873)
    solver = RingMotion()
    initial = Survey().pose
    inputs = []
    outputs = []
    for f in sorted(folder.glob("*.npz")):
        with np.load(f) as z:
            point = np.r_[z["pick"][:2], z["tip"]]
        for trial in range(3 if augment else 1):
            xyz = point.copy()
            if trial:
                xyz[:4] += rng.uniform(-0.018, 0.018, 4)
            solver.reset(xyz[:2], xyz[2:], initial)
            inputs.append(xyz)
            outputs.append([np.r_[q, grip] for q, grip, _ in solver.plan])
    return [torch.from_numpy(np.asarray(x, np.float32)) for x in (inputs, outputs)]


def train(root, weights):
    torch.manual_seed(139)
    torch.set_num_threads(2)
    rng = np.random.default_rng(182)
    x, y = examples(root / "train", True)
    v, vy = examples(root / "dev", False)
    mean = x.mean(0)
    scale = x.std(0).clamp_min(0.01)
    x = (x - mean) / scale
    v = (v - mean) / scale
    base = torch.linalg.lstsq(
        basis(x).double(), y[:, :, :6].reshape(len(y), -1).double(), rcond=1e-6
    ).solution.float()
    resid = y[:, :, :6] - (basis(x) @ base).reshape(-1, 8, 6)
    rescale = resid.std(0).clamp_min(0.0001)
    label = torch.cat([resid / rescale, y[:, :, 6:]], -1)
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    best = float("inf")
    for step in range(1000):
        ids = rng.integers(len(x), size=32)
        out, kl = net(x[ids, :2], x[ids, 2:], label[ids])
        loss = (
            F.smooth_l1_loss(out[:, :, :6], label[ids, :, :6])
            + 0.3 * F.binary_cross_entropy_with_logits(out[:, :, 6], y[ids, :, 6])
            + 0.02 * kl
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 499:
            opt.param_groups[0]["lr"] = 0.0004
        if (step + 1) % 100 == 0:
            with torch.inference_mode():
                p, _ = net(v[:, :2], v[:, 2:])
                err = (
                    (
                        (basis(v) @ base).reshape(-1, 8, 6)
                        + p[:, :, :6] * rescale
                        - vy[:, :, :6]
                    )
                    .abs()
                    .mean()
                    .item()
                )
                grip = ((p[:, :, 6] > 0) == (vy[:, :, 6] > 0.5)).float().mean().item()
            print(step + 1, len(x), len(v), err, grip, flush=True)
            criterion = err + 0.1 * (1 - grip)
            if criterion < best:
                best = criterion
                torch.save(
                    {
                        "weights": net.state_dict(),
                        "mean": mean,
                        "scale": scale,
                        "base": base,
                        "rescale": rescale,
                        "train_chunks": len(x),
                        "dev_chunks": len(v),
                        "dev_joint_mae": err,
                        "dev_grip": grip,
                        "step": step + 1,
                    },
                    weights / "ring_act.pt",
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    a = p.parse_args()
    train(a.root, a.weights)
