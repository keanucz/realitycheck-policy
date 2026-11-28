# Vendored from jooncodex's ring ACT candidate (team release jooncodex-ring-act-c3d42e5, source commit
# c3d42e5 on jooncodex/astra-act-ring), code/experiments/astra_act_ring/size.py. Code unchanged except import paths:
# experiments.astra_act.* -> relative (policy.ring_act.astra_act.*).
"""Resolve bolt size visually if the instruction leaves the diameter unspecified."""

import argparse
from pathlib import Path

import numpy as np

from .refine import Refiner, crop, gray
from .survey import Survey


def descriptor(im, center):
    patch, _ = crop(im, center)
    # Contrast-normalized blocks around the shank and its visible top.
    a = patch[4:44, 4:44].reshape(10, 4, 10, 4).mean((1, 3))
    return ((a - a.mean()) / max(a.std(), 5)).ravel()


def descriptors(refiner, survey, im, q, xy):
    centers = [survey.pixel(q, np.r_[xy, height]) for height in (0.08494, 0.1187)]
    # Recenter each crop using the corresponding heatmap. Both parallax
    # hypotheses contribute so the size decision does not require a size prior.
    pairs = [
        refiner.predict(im, [uv, uv], large)[1]
        for uv, large in zip(centers, [False, True])
    ]
    return np.r_[
        descriptor(im, pairs[0]),
        descriptor(im, pairs[1]),
        (np.asarray(pairs) - centers).ravel() / 10,
    ]


def build(root, weights):
    refiner = Refiner(weights / "wrist.pt")
    survey = Survey()
    sets = []
    for split in ("train", "dev"):
        xs = []
        ys = []
        for f in sorted((root / f"survey-{split}").glob("*.npz")):
            with np.load(f) as z:
                im = gray(z["jpeg"])
                q = z["q"]
                tip = z["tip"]
            seed = int(f.stem.split("-")[-1])
            rng = np.random.default_rng(seed)
            for delta in rng.normal(0, 0.005, (3, 2)):
                xs.append(descriptors(refiner, survey, im, q, tip[:2] + delta))
                ys.append(1 if "ring_30" in f.name else -1)
        sets.append((np.asarray(xs), np.asarray(ys)))
    (x, y), (v, truth) = sets
    center = x.mean(0)
    X = np.column_stack([np.ones(len(x)), x - center])
    w = np.linalg.solve(X.T @ X + 8 * np.eye(X.shape[1]), X.T @ y)
    pred = (np.column_stack([np.ones(len(v)), v - center]) @ w) > 0
    print(
        "size validation:",
        int((pred == (truth > 0)).sum()),
        "/",
        len(v),
        "jittered crops",
    )
    np.savez(weights / "size.npz", center=center, w=w)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    a = p.parse_args()
    build(a.root, a.weights)
