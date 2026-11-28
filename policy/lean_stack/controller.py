# Vendored from jooncodex's team release jooncodex-lean-stack-da1ca2d, code/experiments/astra_act_pocket/controller.py.
# Code unchanged except import paths: experiments.astra_act_ring.* -> policy.ring_act.astra_act_ring.*
# (byte-identical there), experiments.astra_act_pocket.* -> relative. policy.rc_v1.* resolves to the router's
# own policy/rc_v1.
"""Observation-driven M36 seating using an overhead wrist survey and the team's motion stages."""

from types import SimpleNamespace

import numpy as np
from policy.rc_v1.fixture import (
    nut_approach_stages,
    nut_lay_flat_stages,
    nut_pick_stages,
    nut_place_stages,
)
from policy.rc_v1.geometry import CELL, NOMINAL, fixture_to_world, keypoint_local3
from policy.rc_v1.kinematics import Kinematics
from policy.rc_v1.strategy import Mover

from ..ring_act.astra_act_ring.survey import Survey

from .vision import NutVision


class PocketController:
    def __init__(self, weights, size_mm=36):
        self.part_id = f"nut_m{size_mm}"
        self.seat_id = f"hex_m{size_mm}"
        self.kin = Kinematics()
        self.survey = Survey()
        self.vision = NutVision(weights, size_mm)

    def reset(self):
        self.command = np.array(CELL["home_q"])
        self.mover = Mover(self.kin)
        self.phase = "survey"
        self.tips = 0

    def observe(self, estimate, q):
        xy, edge, yaw, seat, s_yaw = estimate
        fx_yaw = (
            s_yaw
            - CELL["seats_nominal_world"][self.seat_id]["flat_normal_yaw"]
            + NOMINAL["yaw"]
        )
        offset = fixture_to_world(keypoint_local3(self.seat_id), 0, 0, fx_yaw)[:2]
        self.fixture = (*np.subtract(seat, offset), fx_yaw)
        self.part = SimpleNamespace(
            part_id=self.part_id,
            xy=xy,
            pose="on_edge" if edge else "lying",
            flat_yaw=None if edge else yaw,
            axis_xy=np.array([np.cos(yaw), np.sin(yaw)]),
        )
        if edge:
            if self.tips >= 1:
                self.phase = "done"
                return
            self.mover.load(nut_lay_flat_stages(self.kin, q, self.part))
            self.tips += 1
            self.phase = "tip"
        else:
            self.mover.load(nut_approach_stages(self.kin, q, self.part))
            self.phase = "approach"

    def action(self, q, opening, get_estimate):
        for _ in range(5):
            if self.phase == "done":
                return np.zeros(6), 1.0
            if self.phase == "survey":
                if np.max(np.abs(q - self.survey.pose)) > 0.006:
                    cmd = self.mover._safe(
                        q,
                        np.clip(self.survey.pose - self.command, -0.035, 0.035),
                        self.command,
                    )
                    self.command += cmd
                    return cmd, 1.0
                self.observe(get_estimate(), q)
                continue
            motion = self.mover.action(q, opening, self.command)
            if motion is not None:
                self.command += motion[0]
                return motion
            if self.phase == "tip":
                self.phase = "survey"
            elif self.phase == "approach":
                stages = nut_pick_stages(self.kin, q, self.part)
                self.grasp_rot = np.asarray(stages[0].rotation)
                self.grasp_point = np.asarray(stages[0].target)
                self.mover.load(stages)
                self.phase = "pick"
            elif self.phase == "pick":
                self.mover.load(
                    nut_place_stages(
                        self.kin,
                        q,
                        self.part,
                        self.grasp_rot,
                        self.grasp_point,
                        self.fixture,
                        self.seat_id,
                    )
                )
                self.phase = "place"
            else:
                self.phase = "done"
        raise RuntimeError("Unexpected cycle in pocket controller")
