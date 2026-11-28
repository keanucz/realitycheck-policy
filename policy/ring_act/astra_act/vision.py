# Vendored from jooncodex's ring ACT candidate (team release jooncodex-ring-act-c3d42e5, source commit
# c3d42e5 on jooncodex/astra-act-ring), code/experiments/astra_act/vision.py. Code unchanged except import paths:
# experiments.astra_act.* -> relative (policy.ring_act.astra_act.*).
"""Reset-time part and fixture descriptors from the supplied side and goal JPEGs."""

import io

import numpy as np
from PIL import Image
from scipy import ndimage


def shape(mask):
    labels, count = ndimage.label(ndimage.binary_closing(mask))
    if not count:
        return np.zeros(10)
    counts = np.bincount(labels.ravel())[1:]
    if counts.max() < 12:
        return np.zeros(10)
    y, x = np.nonzero(labels == counts.argmax() + 1)
    dx, dy = (x - x.mean()) / 40, (y - y.mean()) / 40
    return np.array(
        [
            x.mean() / 640,
            y.mean() / 360,
            dx.std(),
            dy.std(),
            (dx * dy).mean(),
            (dx**3).mean(),
            (dy**3).mean(),
            (dx * dx * dy).mean(),
            (dx * dy * dy).mean(),
            np.log1p(len(x)),
        ]
    )


def visual_features(frames, instruction):
    features = [float("washer" in instruction.lower())]
    for view in ("left", "right"):
        cur, goal = [
            np.asarray(Image.open(io.BytesIO(frames[key].tobytes())), dtype=np.int16)
            for key in (view, "goal_" + view)
        ]
        delta = (cur - goal).mean(axis=2)
        metal = (np.ptp(cur, axis=2) < 70) & (cur.max(axis=2) > 80)
        cyan = (cur[:, :, 1] > cur[:, :, 0] + 40) & (cur[:, :, 2] > cur[:, :, 0] + 40)
        features.extend(shape((delta > 28) & metal))
        features.extend(shape(cyan))
    return np.asarray(features, np.float32)
