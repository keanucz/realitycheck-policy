"""natalie's camera-only policy, v1: tray placements (bolt or washer lying flat).

Each step: read the instruction, look (YOLO part detector + fixture seat keypoints), turn pixels into
world points with the exact wrist camera (side cameras as fallback), then pick and place with the
staged mover. Anything v1 cannot do yet holds still (safe, scores partial progress at most).

Weights (the Hugging Face snapshot mounted at /weights, RC_WEIGHTS_DIR):
  rc_v1/part_seg.pt      YOLO11s-seg, 14 classes (fixture + every kit part)
  rc_v1/fixture_pose.pt  YOLO11s-pose, fixture with 11 keypoints
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

try:  # the judged image and the starter both provide rc_sdk; keep the class usable without it in tools
    from rc_sdk.policy import Policy
except ImportError:  # pragma: no cover
    Policy = object

from .geometry import CELL, fixture_to_world, keypoint_local3, seat_local
from .kinematics import Kinematics
from .perception import Perception, decode_jpeg, nominal_cameras
from .strategy import HOVER_Z, Mover, pick_stages, place_in_tray_stages

KIT_TARGETS = {"bolt": ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100"),
               "nut": ("nut_m24", "nut_m30", "nut_m36"),
               "washer": ("washer_m33",)}
SIZE = {pid: (CELL["parts"][pid]["diameter"] or CELL["parts"][pid]["across_flats"] or 0.0) for pid in CELL["parts"]}
REFINE_MAX_SHIFT = 0.04   # metres: a wrist re-look that moves the pinch further than this is distrusted


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def parse_instruction(text: str) -> dict:
    """Which part shape, which size rule and which kind of seat the instruction asks for (v1: one goal)."""
    t = text.lower()
    shape = "washer" if "washer" in t else "nut" if re.search(r"\bnuts?\b", t) else "bolt" if "bolt" in t else None
    size = "small" if re.search(r"small|smaller|smallest|shorter", t) else \
           "large" if re.search(r"large|larger|largest|bigger|biggest|longer", t) else None
    seat = "tray" if "tray" in t else "hole" if "hole" in t or "bore" in t else "pocket" if "pocket" in t else None
    return {"shape": shape, "size": size, "seat": seat}


class EpisodeState:
    def __init__(self):
        self.phase = "look"
        self.mover: Mover | None = None
        self.goal: dict = {}
        self.target = None
        self.fixture = None
        self.grasp_rot = None
        self.cache: dict[int, dict] = {}
        self.notes: list[str] = []


class NataliePolicyV1(Policy):
    """Policy class for rc_sdk (manifest entry_point: "policy.rc_v1.policy:NataliePolicyV1")."""

    def load(self) -> None:
        t = time.time()
        # Judged runs are offline and only /scratch is writable: keep Ultralytics from writing or phoning home.
        scratch = Path("/scratch") if Path("/scratch").is_dir() else Path(os.environ.get("TMPDIR", "/tmp"))
        os.environ.setdefault("YOLO_CONFIG_DIR", str(scratch / "ultralytics"))
        os.environ.setdefault("YOLO_OFFLINE", "1")
        w = weights_dir() / "rc_v1"
        self.kin = Kinematics()
        self.perc = Perception(str(w / "part_seg.pt"), str(w / "fixture_pose.pt") if (w / "fixture_pose.pt").exists() else None)
        self.episodes: dict[str, EpisodeState] = {}
        dummy = np.zeros((360, 640, 3), np.uint8)  # warm the models once
        self.perc.detect_parts(dummy, "wrist")
        self.perc.detect_seats(dummy)
        print(f"[rc_v1] loaded in {time.time() - t:.1f}s from {w}", flush=True)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _hold() -> dict:
        return {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}

    def _views(self, obs) -> dict[str, np.ndarray]:
        return {k: decode_jpeg(v) for k, v in obs["images"].items()}

    def _choose(self, goal: dict, views, cams):
        shape = goal["shape"]
        if shape is None:
            return None
        ests = [e for pid in KIT_TARGETS[shape] if (e := self.perc.find(pid, views, cams)) is not None]
        if not ests:
            return None
        if goal["size"] == "small":
            return min(ests, key=lambda e: SIZE[e.part_id])
        if goal["size"] == "large":
            return max(ests, key=lambda e: SIZE[e.part_id])
        return max(ests, key=lambda e: e.conf)

    # ------------------------------------------------------------------ the step
    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        ep_id, step = str(obs.get("episode_id")), int(obs.get("step", 0))
        st = self.episodes.get(ep_id)
        if st is None:
            st = self.episodes[ep_id] = EpisodeState()
            if len(self.episodes) > 8:
                self.episodes.pop(next(iter(self.episodes)))
        if step in st.cache:  # a repeated request for a step already answered
            return st.cache[step]
        try:
            action = self._act(st, obs)
        except Exception as exc:  # never crash the episode: hold still and say why in the log
            st.notes.append(f"step {step}: {type(exc).__name__}: {exc}")
            print(f"[rc_v1] {st.notes[-1]}", flush=True)
            st.phase = "hold"
            action = self._hold()
        st.cache[step] = action
        if len(st.cache) > 64:
            st.cache.pop(min(st.cache))
        return action

    def _act(self, st: EpisodeState, obs) -> dict:
        prop = obs["proprio"]
        q, opening = np.asarray(prop["joint_pos"], float), float(prop["gripper"])

        if st.phase == "look":
            st.goal = parse_instruction(obs.get("instruction", ""))
            if st.goal["seat"] != "tray":
                st.phase = "hold"
                st.notes.append(f"v1 handles tray goals only: {st.goal}")
                return self._hold()
            views = self._views(obs)
            nominal = nominal_cameras(self.kin.wrist_camera(q))
            kps = {c: self.perc.detect_seats(img) for c, img in views.items()}
            st.fixture = self.perc.fixture_pose(views, nominal, keypoints=kps)
            cams = self.perc.calibrate_sides(kps, st.fixture, nominal)  # side cameras: this episode's real pose
            st.notes.append("calibrated: " + ",".join(c for c in ("left", "right") if cams[c] is not nominal[c]))
            st.target = self._choose(st.goal, views, cams)
            if st.fixture is None or st.target is None:
                st.phase = "hold"
                st.notes.append(f"look failed: fixture={st.fixture} target={st.target}")
                return self._hold()
            st.mover = Mover(self.kin)
            st.mover.load(pick_stages(self.kin, q, st.target.xy, st.target.axis_xy)[:1])  # approach first
            st.phase = "approach"

        if st.phase == "approach":
            a = st.mover.action(q, opening)
            if a is not None:
                return self._out(a)
            # Above the part: look again with the wrist camera (exact pose) and refine the grasp.
            views = {"wrist": decode_jpeg(obs["images"]["wrist"])}
            cams = {"wrist": self.kin.wrist_camera(q)}
            again = self.perc.find(st.target.part_id, views, cams, order=("wrist",))
            if again is not None and np.linalg.norm(again.xy - st.target.xy) < REFINE_MAX_SHIFT:
                st.notes.append(f"refined pinch by {np.linalg.norm(again.xy - st.target.xy) * 1000:.0f} mm")
                st.target = again
            stages = pick_stages(self.kin, q, st.target.xy, st.target.axis_xy)[1:]
            st.grasp_rot = stages[0].rotation
            st.mover.load(stages)
            st.phase = "pick"

        if st.phase == "pick":
            a = st.mover.action(q, opening)
            if a is not None:
                return self._out(a)
            if not (0.05 < opening < 0.95):
                st.notes.append(f"grasp missed (opening {opening:.2f})")
            x, y, yaw = st.fixture
            tray = fixture_to_world(keypoint_local3("tray"), x, y, yaw)[:2]
            ax_local = seat_local("bore_m24") - seat_local("bore_m30")
            c, s = np.cos(yaw), np.sin(yaw)
            tray_axis = np.array([c * ax_local[0] - s * ax_local[1], s * ax_local[0] + c * ax_local[1]])
            st.mover.load(place_in_tray_stages(self.kin, q, st.grasp_rot, tray, tray_axis))
            st.phase = "place"

        if st.phase == "place":
            a = st.mover.action(q, opening)
            if a is not None:
                return self._out(a)
            st.phase = "hold"
        return self._hold()

    @staticmethod
    def _out(a) -> dict:
        dq, g = a
        return {"type": "joint_delta", "values": [round(float(v), 6) for v in dq], "gripper": float(g)}
