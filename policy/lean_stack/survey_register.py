"""Fixture registration at lean_stack's wrist survey, for fixture poses outside its training range.

lean_stack reads the two bores off the survey JPEG with a linear model of the cyan blob's shape (stack_pose.npz),
fitted on public-profile scenes (fixture within +-4 cm / +-15 deg of nominal). Past that it saturates: on the
eval profile (+-6 cm / +-35 deg) it under-reads the yaw by 7-22 deg, the bore it gives is 8-43 mm off and the
washer is put down outside the engine's 5 mm centring tolerance (tools/stack_diag.py, natalie/stack-eval).

This registers the fixture geometrically instead (policy/rc_v1/fixture_register.py): the survey's wrist camera is
exact (joints) and the whole fixture is in its view at every pose the engine can draw; only the open gripper's left
finger hides part of it, at fixed pixels, and those are left out of the comparison.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..rc_v1.fixture_refine import FixtureRefiner
from ..rc_v1.fixture_register import FixtureRegistration, finger_mask
from ..rc_v1.geometry import fixture_to_world, keypoint_local3

MIN_IOU = 0.88


class SurveyRegistration:
    def __init__(self, kin, refiner: FixtureRefiner | None = None):
        self.kin = kin
        self.reg = FixtureRegistration(refiner)
        self.occluded = finger_mask()

    @property
    def last(self) -> dict:
        return self.reg.last

    def fixture(self, image_bgr: np.ndarray, q):
        """(x, y, yaw) of the fixture from the survey wrist image (BGR), or None when the silhouette does not fit."""
        cam = self.kin.wrist_camera(np.asarray(q, float))
        return self.reg.register(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), cam, self.occluded, MIN_IOU)


def bores(pose) -> np.ndarray:
    """World xy of the M24 and M30 bore mouths, in lean_stack's (24, 30) order."""
    return np.stack([fixture_to_world(keypoint_local3(f"bore_m{n}"), *pose)[:2] for n in (24, 30)])
