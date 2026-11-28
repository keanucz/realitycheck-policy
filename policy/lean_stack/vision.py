# Vendored from jooncodex's team release jooncodex-lean-stack-da1ca2d, code/experiments/astra_act_pocket/vision.py.
# Code unchanged except import paths: experiments.astra_act_ring.* -> policy.ring_act.astra_act_ring.*
# (byte-identical there), experiments.astra_act_pocket.* -> relative. policy.rc_v1.* resolves to the router's
# own policy/rc_v1.
"""Wrist-image landmarks, face orientation and fixture registration for M36 nuts."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from ..ring_act.astra_act_ring.survey import Survey


def region(image, center, size):
    return cv2.getRectSubPix(image, (size, size), tuple(np.asarray(center, np.float32)))


def channel(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


def fixture_features(im):
    b, g, r = im.transpose(2, 0, 1).astype(np.int16)
    mask = ((g - r > 40) & (b - r > 45) & (g > 110)).astype(np.uint8)
    y, x = np.nonzero(mask)
    if len(x) < 40:
        raise ValueError("Fixture not visible in wrist survey")
    center = np.array([np.median(x), np.median(y)])
    patch = region(mask.astype(np.float32), center, 156)
    smooth = cv2.resize(patch, (26, 26), interpolation=cv2.INTER_AREA)
    points = np.stack([x - center[0], y - center[1]], 1)
    directions = np.arange(48) * np.pi / 24
    support = np.quantile(
        points @ np.stack([np.cos(directions), np.sin(directions)]),
        [0.003, 0.02, 0.15, 0.85, 0.98, 0.997],
        axis=0,
    )
    return center, np.r_[center / 25, support.ravel() / 20, smooth.ravel()]


class PatchNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2),
            nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 96),
            nn.ReLU(),
            nn.Linear(96, 7),
        )

    def forward(self, x):
        return self.net(x)


class PartScore(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(1, 12, 5, stride=2),
            nn.ReLU(),
            nn.Conv2d(12, 20, 3, stride=2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(20 * 8 * 8, 48),
            nn.ReLU(),
            nn.Linear(48, 1),
        )


def angle_features(rot):
    edge = abs(rot[2, 2]) < 0.6
    v = rot[:2, 2 if edge else 0]
    a = np.arctan2(v[1], v[0]) * (2 if edge else 6)
    return edge, np.array([np.cos(a), np.sin(a)], np.float32)


class NutVision:
    def __init__(self, path, size_mm=36):
        self.edge_z, self.flat_z, self.pocket_z = {
            36: (0.0275, 0.0155, 0.1),
            30: (0.023, 0.0128, 0.102),
        }[size_mm]
        self.ck = torch.load(path, weights_only=True, map_location="cpu")
        self.net = PatchNet()
        self.net.load_state_dict(self.ck["patch"])
        self.net.eval()
        self.survey = Survey()
        if "discriminator" in self.ck:
            self.ranker = PartScore()
            self.ranker.load_state_dict(self.ck["discriminator"])
            self.ranker.eval()

    def peaks(self, gray):
        search = gray[50:305, 235:515]
        small = cv2.resize(search, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        response = np.maximum.reduce(
            [
                cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED)
                for t in self.ck["templates"].numpy()
            ]
        )
        yy, xx = np.ogrid[: response.shape[0], : response.shape[1]]
        u, v = 2 * xx + 251, 2 * yy + 66
        response[(v > 202) & (u > 419 + 0.50 * (v - 202))] = -1.0
        candidates = []
        for _ in range(6):
            _, score, _, (px, py) = cv2.minMaxLoc(response)
            uv = np.array([2 * px + 251, 2 * py + 66])
            candidates.append((uv, score))
            cv2.circle(response, (px, py), 7, -1.0, -1)
        return candidates

    def find(self, gray):
        peaks = self.peaks(gray)
        if "discriminator" not in self.ck:
            return peaks[0][0]
        patches = np.stack([region(gray, uv, 39) for uv, _ in peaks])
        logits = (
            self.ranker(torch.tensor(patches)[:, None].float() / 128 - 1)
            .flatten()
            .detach()
            .numpy()
        )
        return peaks[np.argmax(logits + 2 * np.array([s for _, s in peaks]))][0]

    @torch.inference_mode()
    def predict(self, im, q):
        gray = channel(im)
        uv = self.find(gray)
        for _ in range(2):
            patch = region(gray, uv, 39)
            out = self.net(torch.tensor(patch)[None, None].float() / 128 - 1)[0].numpy()
            uv = uv + 4 * out[:2]
        edge = out[2] > 0
        v = out[5:] if edge else out[3:5]
        yaw = np.arctan2(v[1], v[0]) / (2 if edge else 6)
        height = self.edge_z if edge else self.flat_z
        center, x = fixture_features(im)
        coef = self.ck["fixture"].numpy()
        fx = np.r_[1.0, x - self.ck["fmean"].numpy()] @ coef
        puv = center + fx[:2]
        return (
            self.survey.xy(q, uv, height),
            edge,
            yaw,
            self.survey.xy(q, puv, self.pocket_z),
            fx[2] / 50,
        )


def train(root, out, steps):
    torch.manual_seed(23)
    torch.set_num_threads(2)
    rng = np.random.default_rng(23)
    files = sorted((root / "train").glob("*.npz"))
    patches = []
    labels = []
    templates = [[], []]
    xs = []
    ys = []
    for f in files:
        im = cv2.imread(str(f.with_suffix(".jpg")))
        with np.load(f) as z:
            uv, target = z["px"]
            edge, direction = angle_features(z["rot"])
            c, x = fixture_features(im)
            xs.append(x)
            ys.append(np.r_[target - c, z["seat_yaw"] * 50])
        gray = channel(im)
        templates[int(edge)].append(
            cv2.resize(region(gray, uv, 32), (16, 16), interpolation=cv2.INTER_AREA)
        )
        for _ in range(6):
            offset = rng.uniform(-5, 5, 2)
            patches.append(region(gray, uv + offset, 39))
            labels.append(np.r_[-offset / 4, edge, direction])
    ts = []
    for pool in templates:
        ts.extend(
            pool[i] for i in rng.choice(len(pool), min(32, len(pool)), replace=False)
        )
    xs = np.stack(xs)
    fm = xs.mean(axis=0)
    x = np.c_[np.ones(len(xs)), xs - fm]
    coef = np.linalg.solve(x.T @ x + 0.025 * np.eye(x.shape[1]), x.T @ ys)
    x = torch.as_tensor(np.stack(patches)).float()[:, None] / 128 - 1
    y = torch.as_tensor(np.stack(labels), dtype=torch.float32)
    net = PatchNet()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    for step in range(steps):
        ids = rng.integers(len(x), size=64)
        v = y[ids]
        edge = v[:, 2:3]
        p = net(x[ids] * torch.empty(64, 1, 1, 1).uniform_(0.9, 1.1))
        angle = torch.where(edge.bool(), p[:, 5:], p[:, 3:5])
        loss = (
            (p[:, :2] - v[:, :2]).square().mean()
            + nn.functional.binary_cross_entropy_with_logits(p[:, 2:3], edge)
            + (angle - v[:, 3:]).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == steps * 2 // 3:
            opt.param_groups[0]["lr"] = 0.0003
    torch.save(
        {
            "patch": net.state_dict(),
            "templates": torch.tensor(np.stack(ts)),
            "fixture": torch.tensor(coef),
            "fmean": torch.tensor(fm),
        },
        out,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=900)
    a = p.parse_args()
    train(a.root, a.out, a.steps)
