"""Stand-in for rc_engine.embodiment, which the judged policy image does not ship.

VisionIKPolicyV3's ArmKinematics only needs robot_spec().compile() plus the gripperframe site and wrist camera
names. policy/rc_v1/assets/robot.xml is the engine's own robot_spec() exported by tools/export_kinematics.py
(mesh geoms removed, compiled inertias frozen), so joints, sites, bodies and the wrist camera are the same.
"""
from __future__ import annotations

from pathlib import Path

import mujoco

ROBOT_XML = Path(__file__).resolve().parents[1] / "rc_v1" / "assets" / "robot.xml"
GRIPPERFRAME = "gripperframe"
WRIST_CAMERA = "wrist"


def robot_spec(**_ignored) -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(ROBOT_XML))
