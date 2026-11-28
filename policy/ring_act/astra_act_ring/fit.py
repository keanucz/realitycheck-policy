# Vendored from jooncodex's ring ACT candidate (team release jooncodex-ring-act-c3d42e5, source commit
# c3d42e5 on jooncodex/astra-act-ring), code/experiments/astra_act_ring/fit.py. Code unchanged except import paths:
# experiments.astra_act.* -> relative (policy.ring_act.astra_act.*).
"""Fit a camera landmark regressor to the teacher's pick and release locations."""

import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def component(mask, exclude=None):
    labels, _n = ndimage.label(ndimage.binary_closing(mask))
    regions = ndimage.find_objects(labels)
    sizes = np.bincount(labels.ravel())[1:]
    for ix in np.argsort(-sizes):
        if sizes[ix] < 12:
            break
        ys, xs = regions[ix]
        y, x = np.where(labels[ys, xs] == ix + 1)
        x = x + xs.start
        y = y + ys.start
        u, v = x.mean(), y.mean()
        if exclude is not None and np.hypot(exclude[0] - u, exclude[1] - v) < 20:
            continue
        return np.array(
            [
                u,
                v,
                np.median(x),
                np.median(y),
                x.min(),
                x.max(),
                y.min(),
                y.max(),
                len(x),
            ]
        )
    return np.zeros(9)


def features(frames):
    features = []
    for view in ("left", "right", "wrist"):
        cur, goal = [
            np.asarray(Image.open(io.BytesIO(frames[p + view].tobytes())), np.int16)
            for p in ("", "goal_")
        ]
        diff = (cur - goal).mean(2)
        p = component((diff > 22) & (np.ptp(cur, axis=2) < 70) & (cur.max(2) > 80))
        b = component(
            (diff < -18) & (np.ptp(goal, axis=2) < 70) & (goal.max(2) > 80), p[:2]
        )
        fixture = component(
            (cur[:, :, 1] > cur[:, :, 0] + 40) & (cur[:, :, 2] > cur[:, :, 0] + 40)
        )
        features.append(np.stack([p, b, fixture]))
    return np.array(features)


class Predictor:
    def __init__(self, path):
        self.params = dict(np.load(path))

    def predict(self, frames, instruction):
        return self.from_features(features(frames), instruction)

    def from_features(self, f, instruction):
        vals = []
        for i in (0, 1):
            fs = f[:, [i, 2], :].ravel()
            vals.extend(regress(self.params, i, fs))
        return np.r_[vals, 0.08494 if "m24" in instruction.lower() else 0.1187]


def regress(params, i, x):
    ix = params[f"ix{i}"]
    x = x[ix]
    center = params[f"center{i}"]
    scale = params[f"scale{i}"]
    x = np.clip((x - center) / scale, -8, 8)
    return np.r_[1, x] @ params[f"w{i}"]


def samples(root, split):
    cache = root / f"{split}-features.npz"
    if cache.exists():
        data = np.load(cache)
        return data["x"], data["y"], data["inst"]
    xs = []
    ys = []
    inst = []
    for f in sorted((root / split).glob("*.npz")):
        with np.load(f) as z:
            xs.append(features(z))
            ys.append(np.r_[z["pick"][:2], z["tip"]])
            inst.append(str(z["instruction"]))
    np.savez(cache, x=xs, y=ys, inst=inst)
    return np.array(xs), np.array(ys), np.array(inst)


def main(root):
    x, y, _ = samples(root, "train")
    xv, yv, _inst = samples(root, "dev")
    best = {}
    for i in (0, 1):
        raw = x[:, :, [i, 2], :].reshape(len(x), -1)
        vraw = xv[:, :, [i, 2], :].reshape(len(xv), -1)
        labels = y[:, 2 * i : 2 * i + 2]
        candidates = []
        for cams in ((0, 1), (0, 1, 2), (0,), (1,), (2,)):
            ix = np.concatenate([np.arange(18 * c, 18 * c + 18) for c in cams])
            sub = raw[:, ix]
            center = sub.mean(0)
            scale = sub.std(0).clip(0.5)
            X = np.column_stack(
                [np.ones(len(x)), np.clip((sub - center) / scale, -8, 8)]
            )
            for lam in (0.005, 0.1, 1.0):
                w = np.linalg.solve(
                    X.T @ X + lam * np.diag([0] + [1] * len(ix)), X.T @ labels
                )
                params = {
                    f"ix{i}": ix,
                    f"center{i}": center,
                    f"scale{i}": scale,
                    f"w{i}": w,
                }
                err = 1000 * np.linalg.norm(
                    np.array([regress(params, i, v) for v in vraw])
                    - yv[:, 2 * i : 2 * i + 2],
                    axis=1,
                )
                candidates.append(
                    (np.median(err) + 0.5 * err.mean(), params, err, cams, lam)
                )
        _, params, err, cams, lam = min(candidates, key=lambda t: t[0])
        best.update(params)
        print(
            i,
            cams,
            lam,
            "mean/median/max mm",
            err.mean(),
            np.median(err),
            err.max(),
            flush=True,
        )
    np.savez(root / "landmarks.npz", **best)
    print("heights", np.unique(y[:, -1].round(3)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
