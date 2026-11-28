# Vendored from jooncodex's stack candidate (team release jooncodex-stack-83e402b),
# code/experiments/astra_act_pocket/stackvision.py. Code unchanged except import paths:
# experiments.astra_act_pocket.vision -> policy.pocket_act (its fixture_features is identical there),
# experiments.astra_act_ring.survey -> policy.ring_act.
"""Wrist-localized washer and bore centres at the survey pose."""

import cv2
import numpy as np

from ..pocket_act.astra_act_pocket.vision import fixture_features
from ..ring_act.astra_act_ring.survey import Survey


class StackVision:
    def __init__(self, file):
        with np.load(file) as weights:
            self.templates = weights["templates"]
            self.mean = weights["mean"]
            self.coef = weights["coef"]
        self.survey = Survey()

    def predict(self, image, q, size):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # The right-hand portion of the tabletop is visible below the wrist.
        search = gray[35:310, 225:525]
        best_score = -1
        for template in self.templates:
            scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, peak = cv2.minMaxLoc(scores)
            if score > best_score:
                best_score = score
                x, y = peak
                near = scores[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
                v, u = np.indices(near.shape)
                weights = np.exp(40 * (near - score))
                h = (len(template) - 1) / 2
                uv = [
                    225 + max(0, x - 1) + (u * weights).sum() / weights.sum() + h,
                    35 + max(0, y - 1) + (v * weights).sum() / weights.sum() + h,
                ]
        center, features = fixture_features(image)
        relative = (np.r_[1.0, features - self.mean] @ self.coef).reshape(2, 2)
        bore = self.survey.xy(q, center + relative[(24, 30).index(size)], 0.115)
        return self.survey.xy(q, uv, 0.0025), np.r_[bore, 0.115]
