# Vendored from jooncodex's ring ACT candidate (team release jooncodex-ring-act-c3d42e5, source commit
# c3d42e5 on jooncodex/astra-act-ring), code/experiments/astra_act_ring/refine.py. Code unchanged except import paths:
# experiments.astra_act.* -> relative (policy.ring_act.astra_act.*).
"""Refine two action landmarks from a live wrist image before executing a placement."""

import argparse
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

HALF = 24


class Localizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 12, 5, padding=2),
            nn.SiLU(),
            nn.Conv2d(12, 16, 5, padding=4, dilation=2),
            nn.SiLU(),
            nn.Conv2d(16, 16, 5, padding=6, dilation=3),
            nn.SiLU(),
            nn.Conv2d(16, 3, 3, padding=1),
        )

    def forward(self, x):
        return self.net(x)


def gray(jpeg):
    return np.asarray(Image.open(io.BytesIO(jpeg.tobytes())).convert("L"))


def crop(im, center):
    u, v = np.rint(center).astype(int)
    x = np.clip(np.arange(u - HALF, u + HALF + 1), 0, im.shape[1] - 1)
    y = np.clip(np.arange(v - HALF, v + HALF + 1), 0, im.shape[0] - 1)
    return im[np.ix_(y, x)], np.array([u - HALF, v - HALF])


def pixel(logits):
    # Compute the centroid only within the strongest local peak.
    v, u = np.unravel_index(logits.argmax(), logits.shape)
    yy, xx = np.mgrid[: logits.shape[0], : logits.shape[1]]
    prob = np.exp(logits - logits.max()) * ((xx - u) ** 2 + (yy - v) ** 2 < 36)
    return np.array([(xx * prob).sum(), (yy * prob).sum()]) / prob.sum()


class Refiner:
    def __init__(self, path):
        torch.set_num_threads(1)
        self.net = Localizer()
        self.net.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)
        )
        self.net.eval()

    @torch.inference_mode()
    def predict(self, im, pixels, large):
        pairs = [crop(im, uv) for uv in pixels]
        x = torch.from_numpy(np.stack([p for p, _ in pairs])).float()[:, None] / 128 - 1
        logits = self.net(x).numpy()
        return np.array(
            [
                off + pixel(logits[i, k])
                for i, ((_, off), k) in enumerate(zip(pairs, [0, 2 if large else 1]))
            ]
        )


def data(folder):
    rows = []
    for f in sorted(folder.glob("*.npz")):
        z = np.load(f)
        im = gray(z["jpeg"])
        for k, uv in zip([0, 1 + int("ring_30" in f.name)], z["px"]):
            rows.append((im, uv, k))
    return rows


def train(root, steps):
    torch.manual_seed(42)
    torch.set_num_threads(3)
    rng = np.random.default_rng(42)
    rows = data(root / "survey-train")
    dev = data(root / "survey-dev")
    if len(rows) < 200 or len(dev) < 12:
        raise ValueError((len(rows), len(dev)))
    model = Localizer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    yy, xx = np.mgrid[: 2 * HALF + 1, : 2 * HALF + 1]

    def batch(rows, ids, noise):
        patches = []
        coords = []
        kinds = []
        for idx, shift in zip(ids, noise):
            im, uv, k = rows[idx]
            patch, off = crop(im, uv + shift)
            patches.append(patch)
            coords.append(uv - off)
            kinds.append(k)
        return (
            torch.from_numpy(np.stack(patches)).float()[:, None] / 128 - 1,
            np.array(coords),
            np.array(kinds),
        )

    ids = np.arange(len(dev))
    vx, vc, vk = batch(dev, ids, rng.uniform(-9, 9, (len(ids), 2)))
    best = float("inf")
    for step in range(steps):
        ids = rng.integers(len(rows), size=32)
        x, coords, k = batch(rows, ids, rng.uniform(-13, 13, (len(ids), 2)))
        x = x * torch.empty(len(x), 1, 1, 1).uniform_(0.85, 1.15) + torch.empty(
            len(x), 1, 1, 1
        ).uniform_(-0.08, 0.08)
        target = np.exp(
            -(
                (xx - coords[:, 0, None, None]) ** 2
                + (yy - coords[:, 1, None, None]) ** 2
            )
            / (2 * 1.4**2)
        )
        target /= target.sum((1, 2), keepdims=True)
        out = model(x)[np.arange(len(x)), k].flatten(1).log_softmax(-1)
        loss = -(out * torch.from_numpy(target).float().flatten(1)).sum(-1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step + 1 == steps // 2:
            for group in optimizer.param_groups:
                group["lr"] = 0.001
        if (step + 1) % 100 == 0 or step + 1 == steps:
            with torch.inference_mode():
                maps = model(vx)[np.arange(len(vx)), vk].numpy()
                e = np.linalg.norm(np.stack([pixel(m) for m in maps]) - vc, axis=1)
            print(
                step + 1,
                len(rows),
                len(dev),
                "dev mean/median/p95 px",
                e.mean(),
                np.median(e),
                np.quantile(e, 0.95),
                flush=True,
            )
            if e.mean() < best:
                best = e.mean()
                torch.save(model.state_dict(), root / "wrist.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--steps", type=int, default=900)
    a = p.parse_args()
    train(a.root, a.steps)
