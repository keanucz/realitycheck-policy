"""Zero-shortcut PoseFitPolicy for Reality Check.

Wires together:
  - OfflineEnvAdapter (`experiments/posefit/offline_env.py`): standalone UR12e FK/Jacobian/collision
    model, 3-viewpoint wrist survey, HSV+YOLO fixture pose fit, pure-RGB part discovery & 3D
    silhouette fit, rigid held-part tracking, and lay-down wrist RGB re-fit (ZERO rc_engine).
  - RGBPerception (`experiments/posefit/rgb_perception.py`): offline YOLO11-seg instance masks,
    part class, and resting state.
  - TaskRouter + GeneralController (`experiments/posefit/task_router.py`, `general_controller.py`):
    natural-language goal routing + safety-boxed 6-task manipulation skills.
"""
from __future__ import annotations

import base64
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rc_sdk.contract import MAX_JOINT_DELTA
from rc_sdk.policy import Policy

MAX_CHUNK = 16
SURVEY_SETTLE_STEPS = 2


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def find_yolo_weights(wdir: Path) -> Path | None:
    """Locate YOLO-seg weights inside RC_WEIGHTS_DIR (prefers v2 > v1 > any .pt)."""
    if not wdir.exists():
        return None
    for name in ("rgb_seg_v2_best.pt", "rgb_seg_best.pt", "best.pt"):
        cand = wdir / name
        if cand.is_file():
            return cand
    pts = sorted(wdir.rglob("*.pt"))
    if not pts:
        return None
    for p in pts:
        if "v2" in str(p).lower():
            return p
    return pts[0]


def decode_jpeg_rgb(b64_str: str) -> np.ndarray:
    buf = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode JPEG observation frame")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def clamp_joint_delta(values: list[float] | np.ndarray, gripper: float) -> dict[str, Any]:
    clamped = [max(-MAX_JOINT_DELTA, min(MAX_JOINT_DELTA, float(v))) for v in values]
    return {
        "type": "joint_delta",
        "values": clamped,
        "gripper": max(0.0, min(1.0, float(gripper))),
    }


def make_action_chunk(steps: list[tuple[list[float] | np.ndarray, float]]) -> dict[str, Any]:
    if not steps:
        return clamp_joint_delta([0.0] * 6, 1.0)
    if len(steps) == 1:
        dq, g = steps[0]
        return clamp_joint_delta(dq, g)
    clipped = steps[:MAX_CHUNK]
    actions = [clamp_joint_delta(dq, g) for dq, g in clipped]
    return {
        "type": "action_chunk",
        "chunk_len": len(actions),
        "actions": actions,
    }


class PoseFitPolicy(Policy):
    """Zero-shortcut offline policy: wrist survey -> RGB masks -> 3D pose fit -> GeneralController."""

    def __init__(self) -> None:
        self.ready = False
        self._env = None
        self._perc = None
        self._ctrl = None
        self._episode_id: str | None = None
        self._phase: str = "init"
        self._survey_wp_idx: int = 0
        self._survey_frames: list[Any] = []
        self._survey_perc: list[Any] = []
        self._survey_fix_est: Any = None
        self._survey_discovered: list[Any] = []
        self._rescan_wp_idx: int = 0
        self._rescan_done: bool = False
        self._refit_done_for: str | None = None

    def load(self) -> None:
        """Load offline YOLO-seg weights from RC_WEIGHTS_DIR and initialize standalone FK model."""
        import torch
        from policy.posefit.offline_env import OfflineEnvAdapter
        from policy.posefit.rgb_perception import RGBPerception

        self._env = OfflineEnvAdapter()
        wdir = weights_dir()
        wpath = find_yolo_weights(wdir)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        if wpath is not None:
            self._perc = RGBPerception(
                weights=wpath,
                device=device,
                imgsz=960,
                conf=0.20,
                iou=0.55,
                fixture_mode="hsv",
            )
            self._perc.warmup()
        else:
            self._perc = None

        self.ready = True
        print(
            f"[posefit] loaded (weights={wpath}, device={device}, perc={self._perc is not None})",
            flush=True,
        )

    def _reset_episode(self, episode_id: str, obs: dict[str, Any]) -> None:
        from policy.posefit.offline_env import HOME_Q

        self._episode_id = episode_id
        self._task_id = str(obs.get("task_id", ""))
        if self._env is not None:
            self._env.task_id = self._task_id
        # set the router's task id at episode start, before ANY routing or inventory check of this episode
        from policy.posefit import task_router as _task_router_reset
        _task_router_reset.set_task_id(self._task_id)
        self._phase = "survey"
        self._survey_wp_idx = 0
        self._survey_frames = []
        self._survey_perc = []
        self._survey_fix_est = None
        self._survey_discovered = []
        self._rescan_wp_idx = 0
        self._rescan_done = False
        self._ctrl = None
        self._refit_done_for = None
        q0 = obs.get("proprio", {}).get("joint_pos", HOME_Q)
        self._env.reset_state(HOME_Q if int(obs.get("step", 0)) == 0 else q0, str(obs.get("instruction", "")))

    def _fast_survey_on(self) -> bool:
        raw = os.environ.get("RC_FAST_SURVEY_TASKS", "bolt_to_tray,2").strip()
        if not raw or raw.lower() in ("0", "off", "none", "false"):
            return False
        tid = getattr(self, "_task_id", "")
        ids = [a.strip() for a in raw.split(",") if a.strip()]
        return "*" in ids or (bool(tid) and tid in ids)

    def _survey_waypoints(self):
        from policy.posefit.offline_env import SURVEY_WAYPOINTS, SURVEY_WAYPOINTS_2V

        return SURVEY_WAYPOINTS_2V if self._fast_survey_on() else SURVEY_WAYPOINTS

    def _plan_survey_chunk(self, q_goal: np.ndarray, *, settle_steps: int | None = None) -> list[tuple[np.ndarray, float]]:
        steps: list[tuple[np.ndarray, float]] = []
        n_settle = SURVEY_SETTLE_STEPS if settle_steps is None else int(settle_steps)
        for _ in range(MAX_CHUNK):
            cur = self._env.target.copy()
            if float(np.max(np.abs(q_goal - cur))) < 1e-4:
                break
            dq = self._env.safe_survey_step(cur, q_goal)
            dq_c = self._env.on_action_step(dq, 1.0, advance_sim_q=False)
            steps.append((dq_c, 1.0))
        # Append settle steps if reached goal and room remains in chunk
        if float(np.max(np.abs(q_goal - self._env.target))) < 1e-4:
            for _ in range(min(n_settle, MAX_CHUNK - len(steps))):
                dq_c = self._env.on_action_step(np.zeros(6), 1.0, advance_sim_q=False)
                steps.append((dq_c, 1.0))
        return steps

    def _finish_survey(self, obs: dict[str, Any], *, is_rescan: bool = False) -> bool:
        from policy.posefit.general_controller import GeneralController
        from policy.posefit.offline_env import discover_and_fit_parts, estimate_fixture_pose
        from policy.posefit.wrist_rescan import (
            MAX_RESCAN_STEP,
            RESCAN_WAYPOINTS,
            incremental_rescan_discover,
            inventory_mismatches,
            is_rescan_enabled,
            refine_discovered_parts,
        )

        rescan_on = is_rescan_enabled()
        instruction = str(obs.get("instruction", ""))
        if self._perc is not None:
            if not is_rescan:
                self._survey_perc = [self._perc.predict(fr.rgb) for fr in self._survey_frames]
                fix_est = estimate_fixture_pose(self._survey_frames, perc_results=self._survey_perc)
                self._survey_fix_est = fix_est
                discovered = discover_and_fit_parts(
                    self._survey_frames, self._survey_perc, fix_est, instruction=instruction
                )
                if rescan_on:
                    discovered = refine_discovered_parts(
                        self._survey_frames,
                        self._survey_perc,
                        fix_est,
                        discovered,
                        instruction=instruction,
                        allow_clutter_recovery=False,
                        budget_sec=0.8,
                    )
                self._survey_discovered = discovered
            else:
                fix_est = self._survey_fix_est
                if fix_est is None:
                    fix_est = estimate_fixture_pose(self._survey_frames, perc_results=self._survey_perc)
                    self._survey_fix_est = fix_est
                discovered = incremental_rescan_discover(
                    self._survey_frames,
                    self._survey_perc,
                    fix_est,
                    self._survey_discovered,
                    instruction=instruction,
                    budget_sec=1.8,
                )
                self._survey_discovered = discovered
        else:
            fix_est = estimate_fixture_pose(self._survey_frames, perc_results=None)
            self._survey_fix_est = fix_est
            discovered = []
            self._survey_discovered = discovered

        step = int(obs.get("step", 0))
        if (
            rescan_on
            and self._perc is not None
            and not self._rescan_done
            and self._rescan_wp_idx < len(RESCAN_WAYPOINTS)
            and step < MAX_RESCAN_STEP
        ):
            mismatches = inventory_mismatches(instruction, discovered, fix_est.seats)
            if mismatches:
                self._phase = "rescan"
                return False

        self._rescan_done = True
        self._env.set_scene(instruction, fix_est, discovered)
        # task id gate for the ring + second-goal routing (task_router.RC_ROUTER_RING2_TASKS); routing runs in
        # GeneralController.__init__, so the id must be set first
        from policy.posefit import task_router as _task_router
        _task_router.set_task_id(getattr(self, "_task_id", None))
        self._ctrl = GeneralController(self._env)
        self._ctrl.task_id = getattr(self, "_task_id", None)
        self._env.task_id = getattr(self, "_task_id", None)
        self._phase = "execute"
        return True

    def _maybe_refit_after_laydown(self, obs: dict[str, Any]) -> None:
        if self._perc is None or self._ctrl is None:
            return
        stage = self._ctrl.stage
        if not stage.endswith("_laydown"):
            self._refit_done_for = None
            return
        pid = self._env._last_released_part
        if pid is None or pid == self._refit_done_for or self._env._held_part is not None:
            return
        _tid = getattr(self, "_task_id", None)
        _tnr_ids = [a.strip() for a in os.environ.get("RC_TIP_REFIT_TASKS", "bolt_and_nut_to_fixture,4").split(",") if a.strip()]
        _tnr = os.environ.get("RC_TIP_REFIT", "1") != "0" and (_tid is None or "*" in _tnr_ids or str(_tid) in _tnr_ids)
        if _tnr and not stage.startswith(f"{pid}_"):
            return
        proprio = obs["proprio"]
        if float(proprio["gripper"]) < 0.85:
            return
        hand_pos, hand_rot = self._env._hand_pose()
        qvel_norm = float(np.linalg.norm(proprio["joint_vel"]))
        # Trigger once arm has lifted back above drop spot and rotated to face down
        if hand_pos[2] > 0.24 and hand_rot[2, 2] < -0.80 and qvel_norm < 0.20:
            rgb = decode_jpeg_rgb(obs["images"]["wrist"])
            ok = self._env.refit_part_from_wrist(pid, rgb, self._perc)
            if ok or not _tnr:
                self._refit_done_for = pid

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        from policy.posefit.offline_env import SURVEY_WAYPOINTS, SurveyFrame

        if not self.ready or self._env is None:
            self.load()

        ep_id = str(obs.get("episode_id", ""))
        step = int(obs.get("step", 0))
        if ep_id != self._episode_id or step == 0:
            self._reset_episode(ep_id, obs)

        self._env.update_from_obs(obs)

        # Phase 1: wrist survey (3-viewpoint default, or 2-viewpoint fast survey on RC_FAST_SURVEY_TASKS)
        if self._phase == "survey":
            survey_wps = self._survey_waypoints()
            settle_n = 0 if self._fast_survey_on() else SURVEY_SETTLE_STEPS
            wp_name, wp_q = survey_wps[self._survey_wp_idx]
            if float(np.max(np.abs(wp_q - self._env.target))) > 1e-4:
                chunk = self._plan_survey_chunk(wp_q, settle_steps=settle_n)
                return make_action_chunk(chunk)

            # Capture current survey viewpoint
            rgb = decode_jpeg_rgb(obs["images"]["wrist"])
            q_meas = np.asarray(obs["proprio"]["joint_pos"], dtype=float)
            self._survey_frames.append(
                SurveyFrame(
                    name=wp_name,
                    step=step,
                    q=q_meas,
                    rgb=rgb,
                    cam=self._env.wrist_cam(),
                    gripper_mask=self._env.gripper_mask(),
                )
            )
            self._survey_wp_idx += 1

            if self._survey_wp_idx < len(survey_wps):
                _, next_q = survey_wps[self._survey_wp_idx]
                chunk = self._plan_survey_chunk(next_q, settle_steps=settle_n)
                return make_action_chunk(chunk)

            # All survey viewpoints captured -> run RGB perception + 3D fit + GeneralController
            self._finish_survey(obs, is_rescan=False)

        # Phase 1b: On-demand oblique wrist re-scan (only if survey inventory disagreed with instruction)
        if self._phase == "rescan":
            from policy.posefit.wrist_rescan import RESCAN_WAYPOINTS

            if self._rescan_wp_idx >= len(RESCAN_WAYPOINTS):
                self._rescan_done = True
                self._finish_survey(obs, is_rescan=True)
            else:
                wp_name, wp_q = RESCAN_WAYPOINTS[self._rescan_wp_idx]
                if float(np.max(np.abs(wp_q - self._env.target))) > 1e-4:
                    chunk = self._plan_survey_chunk(wp_q)
                    if chunk:
                        return make_action_chunk(chunk)
                    # Safety guard if survey step stalled
                    self._rescan_wp_idx += 1
                    if self._rescan_wp_idx >= len(RESCAN_WAYPOINTS):
                        self._rescan_done = True
                        self._finish_survey(obs, is_rescan=True)
                    else:
                        _, next_q = RESCAN_WAYPOINTS[self._rescan_wp_idx]
                        return make_action_chunk(self._plan_survey_chunk(next_q))

                if self._phase == "rescan":
                    rgb = decode_jpeg_rgb(obs["images"]["wrist"])
                    q_meas = np.asarray(obs["proprio"]["joint_pos"], dtype=float)
                    self._survey_frames.append(
                        SurveyFrame(
                            name=wp_name,
                            step=step,
                            q=q_meas,
                            rgb=rgb,
                            cam=self._env.wrist_cam(),
                            gripper_mask=self._env.gripper_mask(),
                        )
                    )
                    if self._perc is not None:
                        self._survey_perc.append(self._perc.predict(rgb))
                    self._rescan_wp_idx += 1

                    done_scan = self._finish_survey(obs, is_rescan=True)
                    if not done_scan and self._rescan_wp_idx < len(RESCAN_WAYPOINTS):
                        _, next_q = RESCAN_WAYPOINTS[self._rescan_wp_idx]
                        chunk = self._plan_survey_chunk(next_q)
                        if chunk:
                            return make_action_chunk(chunk)
                        self._rescan_done = True
                        self._finish_survey(obs, is_rescan=True)

        # Phase 2: Closed-loop execution via GeneralController
        if self._ctrl is None:
            return clamp_joint_delta([0.0] * 6, 1.0)

        self._maybe_refit_after_laydown(obs)

        stage = self._ctrl.stage
        if stage == "done":
            return make_action_chunk([([0.0] * 6, 1.0)] * MAX_CHUNK)

        # Chunking: 4 steps during open-air turns, 1 step during precision grasp/insert/place/laydown
        is_turn = stage.endswith("_turn")
        k_max = 4 if is_turn else 1
        # Height-aware flange-speed cap: fast 0.46 m/s on linear free-air transits (hand_z > 0.21 m),
        # keep _turn at 0.34 m/s so upright bolt turns finish cleanly, and 0.25 m/s close to table/fixture.
        hand_z = float(self._env._hand_pose()[0][2])
        is_free_air = (hand_z > 0.21) and not stage.endswith("_insert") and not stage.endswith("_turn")
        if self._fast_survey_on():
            # free-air cap kept under the 0.6 m/s tool-speed protective stop (SAFETY.md:16-21)
            if is_free_air:
                max_flange_spd = 0.48
            elif hand_z <= 0.16:
                max_flange_spd = 0.25
            elif stage.endswith("_turn"):
                max_flange_spd = 0.40
            else:
                max_flange_spd = 0.36
        elif is_free_air:
            max_flange_spd = 0.46
        elif hand_z <= 0.16:
            max_flange_spd = 0.25
        elif stage.endswith("_turn"):
            max_flange_spd = 0.34
        else:
            max_flange_spd = 0.28 if any(tok in stage for tok in ("grasp", "place", "insert", "ring_toss", "laydown")) else 0.38

        steps: list[tuple[np.ndarray, float]] = []
        first_grip: float | None = None
        for i in range(k_max):
            dq, grip = self._ctrl.act()
            dq = np.asarray(dq, dtype=float)
            spd = self._env.flange_speed(self._env.data.qpos[:6], dq)
            if spd > max_flange_spd:
                dq = dq * (max_flange_spd / spd)
            grip_f = float(np.clip(grip, 0.0, 1.0))
            if first_grip is None:
                first_grip = grip_f
            elif abs(grip_f - first_grip) > 0.1:
                # Gripper state changed mid-chunk; emit up to here so next call gets fresh proprio
                dq_c = self._env.on_action_step(dq, grip_f, advance_sim_q=False)
                steps.append((dq_c, grip_f))
                break
            advance = (i + 1) < k_max
            dq_c = self._env.on_action_step(dq, grip_f, advance_sim_q=advance)
            steps.append((dq_c, grip_f))
            if self._ctrl.stage != stage:
                break

        return make_action_chunk(steps)
