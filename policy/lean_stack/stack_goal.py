# Vendored from jooncodex's team release jooncodex-lean-stack-da1ca2d, code/experiments/astra_act_pocket/stack_goal.py.
# Code unchanged except import paths: experiments.astra_act_ring.* -> policy.ring_act.astra_act_ring.*
# (byte-identical there), experiments.astra_act_pocket.* -> relative. policy.rc_v1.* resolves to the router's
# own policy/rc_v1.
"""Infer the target bore of a washer-and-bolt assembly from its two goal views."""

import base64

import cv2
import numpy as np


def fixture_patch(image):
    """Register the visible fixture and retain the neutral metal on and above it."""
    b, g, r = image.astype(np.int16).transpose(2, 0, 1)
    cyan = ((g - r > 32) & (b - r > 38) & (g > 85)).astype(np.uint8)
    count, _, regions, _ = cv2.connectedComponentsWithStats(cyan)
    if count < 2:
        return None
    x, y, width, height, area = regions[1 + np.argmax(regions[1:, cv2.CC_STAT_AREA])]
    if area < 400 or width < 28 or height < 18:
        return None
    # Include the bolt head when it projects just above the block.
    pad_x, pad_y = round(width * 0.05), round(height * 0.18)
    roi = image[max(0, y - pad_y) : y + height, max(0, x - pad_x) : x + width + pad_x]
    low = roi.min(axis=2).astype(np.float32)
    spread = roi.max(axis=2) - low
    metal = np.clip((low - 85) / 90, 0, 1) * np.clip(1 - spread / 55, 0, 1)
    return cv2.resize(metal, (20, 20), interpolation=cv2.INTER_AREA).ravel()


class StackGoal:
    def __init__(self, path):
        with np.load(path) as model:
            self.coef = model["coef"]

    def predict(self, goal):
        features = []
        for camera in ("left", "right"):
            encoded = goal.get(camera)
            if not encoded:
                return None
            image = cv2.imdecode(
                np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_COLOR
            )
            if image is None:
                return None
            patch = fixture_patch(image)
            if patch is None:
                return None
            features.append(patch)
        margin = np.r_[1.0, *features] @ self.coef
        if abs(margin) < 0.25:
            return None
        return 30 if margin > 0 else 24
