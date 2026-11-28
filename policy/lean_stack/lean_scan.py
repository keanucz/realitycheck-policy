# Vendored from jooncodex's team release jooncodex-lean-stack-da1ca2d, code/experiments/astra_act_pocket/lean_scan.py.
# Code unchanged except import paths: experiments.astra_act_ring.* -> policy.ring_act.astra_act_ring.*
# (byte-identical there), experiments.astra_act_pocket.* -> relative. policy.rc_v1.* resolves to the router's
# own policy/rc_v1.
"""Locate a leaning M24 or M30 bolt from a calibrated wrist view of the fixture."""

import cv2
import numpy as np
from policy.rc_v1.bolt_strategies import DRAWINGS, lean_face_of

BOLT_ID = {24: "bolt_m24x70", 30: "bolt_m30x100"}
# Rest heights in metres from the labelled survey views.
HEIGHTS = {24: (0.0165, 0.079), 30: (0.0205, 0.112)}


class FaceScan:
    def __init__(self, survey):
        self.survey = survey
        self.offsets = np.arange(-0.115, 0.116, 0.0025)

    def candidates(self, image, q, fixture, size):
        face = lean_face_of(fixture)
        inward = np.array(face.inward)
        tangent = np.array([-inward[1], inward[0]])
        face_points = np.array(face.point) + self.offsets[:, None] * tangent
        head_z, tip_z = HEIGHTS[size]
        span = DRAWINGS[BOLT_ID[size]].head_to_tip
        dz = tip_z - head_z
        tip_xy = face_points - inward * (size * 0.0005 * dz / span)
        head_xy = tip_xy - inward * np.sqrt(span**2 - dz**2)
        tips = np.c_[tip_xy, np.full(len(face_points), tip_z)]
        heads = np.c_[head_xy, np.full(len(face_points), head_z)]

        eye, rotation = self.survey.camera_pose(q)

        def project(world):
            p = (world - eye) @ rotation
            return np.c_[
                319.5 - self.survey.f * p[:, 0] / p[:, 2],
                179.5 + self.survey.f * p[:, 1] / p[:, 2],
            ]

        start = project(heads)
        axis = project(tips) - start
        cross = axis[:, ::-1] * np.array([-1.0, 1.0])
        cross /= np.linalg.norm(cross, axis=1)[:, None]
        # Sample the same oriented 11-by-17 patch around each projected bolt.
        pixels = (
            start[:, None, None, :]
            + axis[:, None, None, :] * np.linspace(-0.22, 1.25, 17)[None, None, :, None]
            + cross[:, None, None, :] * np.linspace(-9, 9, 11)[None, :, None, None]
        )
        maps = [pixels[..., i].astype(np.float32).reshape(-1, 17) for i in (0, 1)]
        crops = cv2.remap(image, *maps, cv2.INTER_LINEAR).astype(np.float32)
        crops = crops.reshape(len(face_points), 11, 17, 3)
        low = crops.min(axis=3)
        spread = crops.max(axis=3) - low
        metal = np.clip((low - 75) / 100, 0, 1) * np.clip(1 - spread / 60, 0, 1)
        intensity = (low - low.mean(axis=(1, 2), keepdims=True)) / 50
        cyan = np.clip((crops[..., 1] - crops[..., 2] - 25) / 80, 0, 1)
        features = np.column_stack(
            [
                np.ones(len(face_points)),
                *(p.reshape(len(face_points), -1) for p in (metal, intensity, cyan)),
            ]
        )
        return features, heads, tips, tangent
