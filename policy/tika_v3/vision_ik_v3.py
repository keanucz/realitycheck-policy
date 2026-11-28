# Vendored from tika/realitycheck, branch tikadevin/modal-vla-ik @ f42a5df, experiments/modal_rc/vision_ik_v3.py.
# Code unchanged except import paths: modal_rc.* -> relative (policy.tika_v3.*), and
# rc_engine.embodiment -> .embodiment (rc_engine is not in the judged image; see embodiment.py).
"""Offline camera-only 6-task policy: GoalGraph + Wrist Look-Move-Look + Safe Bounded IK.

Implements `rc_sdk.policy.Policy` as `VisionIKPolicyV3` for schema v3.
Runs completely offline inside `ghcr.io/lucasucal/rc-policy:v13`, loading
YOLO11-seg weights from `$RC_WEIGHTS_DIR/best.pt` (default `/weights/best.pt`).
Zero `modal` imports; never branches on hidden `task_id` strings.
"""
from __future__ import annotations

import math
import re
import os
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
from rc_sdk.policy import Policy

from .goal_graph import GoalGraph, GoalNode, build_goal_graph
from .vision_ik_policy import (
    CONTROL_DT,
    ELBOW_SPEED_CAP,
    FIXTURE_BLOCK_TOP_Z,
    FIXTURE_SEATS_LOCAL,
    FIXTURE_TRAY_FLOOR_Z,
    HOME_Q,
    MAX_CHUNK_LEN,
    MAX_JOINT_DELTA,
    PART_SPECS,
    TABLE_Z,
    TCP_SPEED_CAP,
    ArmKinematics,
    FixturePose2D,
    MaskDet,
    Part3D,
    VisionPerception,
    horizontal_upright_bolt_rot,
    rotation_error_vec,
    top_down_rot,
)

# ---------------------------------------------------------------------------
# Safety & Hardware Constants (a4979fcf cell limits + exact 2F-140 geometry)
# ---------------------------------------------------------------------------

SAFE_JOINT_LOW = np.array(
    [
        math.radians(-255.0),  # J1 min (hard limit -258 deg)
        -6.28,
        math.radians(-157.0),  # J3 min (hard limit -160 deg)
        -6.28,
        -6.28,
        -6.28,
    ],
    dtype=np.float64,
)
SAFE_JOINT_HIGH = np.array(
    [
        math.radians(-81.0),  # J1 max (hard limit -78 deg)
        6.28,
        math.radians(-33.0),  # J3 max (hard limit -30 deg)
        6.28,
        6.28,
        6.28,
    ],
    dtype=np.float64,
)

TOOL0_SPEED_CAP = 0.44  # m/s (a4979fcf protective stop at 0.6 m/s on tool0)
CLOSED_PAD_OFFSET = 0.1056  # m along gripperframe +Z (closed pad centre)
LYING_BOLT_HOLD_DEPTH = 0.1295  # measured bolt axis depth along gripperframe +Z after a top-down grasp of a lying bolt
SAFETY_BOX_PLANES = ((2, -0.20, 1), (1, 0.45, -1), (1, -0.60, 1), (0, -0.50, 1), (0, 0.95, -1))
SAFETY_BOX_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link", "tool0")
BOX_GUARD_MARGIN = 0.02
PRESS_STATES = ("DESCEND_GRASP", "CLOSE_GRIPPER", "DESCEND_PLACE", "DESCEND_PLACE_MID", "OPEN_GRIPPER")
LEAD_CATCHUP_FRAC = 0.35
NUT_ON_EDGE_ASPECT = 0.70  # top-down nut outline short/long below this = nut standing on a flat
LAY_EDGE_NUTS = bool(os.environ.get("RC_LAY_NUT"))
WASHER_RIM_PINCH_THRESH = 0.30  # washer grasp below this aperture = one finger in the hole (centre ~21 mm off)
PAD_TIP_OFFSET_CLOSED = 0.1381  # m along gripperframe +Z to lowest fingertip edge when closed
PAD_TIP_OFFSET_WASHER = 0.1337  # m along gripperframe +Z to lowest fingertip edge at 60 mm OD
GRIPPER_STALL_THRESH = 0.095  # gripper_meas > 0.095 after close confirms grasped part
HIGH_TRANSIT_EE_Z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + 0.30  # clears fixture block + held/standing bolts
RETRY_DROP_STEP = 0.005  # m (-5 mm lower on each grasp retry)
MAX_GRASP_RETRIES = 3


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _horizontal_bolt_rot(approach_yaw: float, x_up: bool = True) -> np.ndarray:
    """Gripperframe rotation with +Z_ee horizontal along `approach_yaw` and +X_ee vertical.

    - `x_up=True`:  +X_ee = [0, 0, +1] (bolt head UP for bore insertion)
    - `x_up=False`: +X_ee = [0, 0, -1] (bolt head DOWN for standing bolt on head in tray)
    """
    if x_up:
        return horizontal_upright_bolt_rot(approach_yaw)
    x_ee = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    z_ee = np.array([math.cos(approach_yaw), math.sin(approach_yaw), 0.0], dtype=np.float64)
    y_ee = np.cross(z_ee, x_ee)
    return np.column_stack([x_ee, y_ee, z_ee])


def _horizontal_nut_rot(approach_yaw: float) -> np.ndarray:
    """+Z_ee horizontal along `approach_yaw`, +Y_ee (finger opening) vertical: holds an on-edge nut axis-vertical."""
    z_ee = np.array([math.cos(approach_yaw), math.sin(approach_yaw), 0.0], dtype=np.float64)
    y_ee = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_ee = np.cross(y_ee, z_ee)
    return np.column_stack([x_ee, y_ee, z_ee])


class VisionIKPolicyV3(Policy):
    """Offline camera-only 6-task policy with GoalGraph planning & wrist look-move-look."""

    # Overhead scan pose giving an unoccluded top-down view of spawn zone + fixture
    SCAN_POS = np.array([0.70, -0.14, TABLE_Z + 0.44], dtype=np.float64)
    SCAN_YAW = 0.0

    def __init__(self) -> None:
        self.kin: ArmKinematics | None = None
        self.vision: VisionPerception | None = None
        self._jt0: np.ndarray | None = None
        self._reset_episode_state()

    def _reset_episode_state(self) -> None:
        self._episode_id: str | None = None
        self._last_step_key: tuple[str, int] | None = None
        self._last_action: dict[str, Any] | None = None

        self.q_target: np.ndarray = HOME_Q.copy()
        self.gripper_target: float = 1.0

        self.state: str = "SCAN_MOVE"
        self.state_steps: int = 0
        self.fixture_pose: FixturePose2D = FixturePose2D()
        self._fixture_wrist_refined: bool = False

        self.goal_dets: dict[str, list[MaskDet]] | None = None
        self.goal_parts: list[Part3D] = []
        self.goal_graph: GoalGraph | None = None
        self.goal_idx: int = 0
        self.retries: int = 0

        # Active grasp/place context
        self.active_part: Part3D | None = None
        self.base_bolt_xy: np.ndarray | None = None
        self._fy_grasp: float = 0.0
        self._head_in_ee_x: float = 1.0  # +1 if bolt head aligns with +X_ee, else -1
        self._grasp_axial_off: float = 0.0
        self._bolt_was_standing: bool = False
        self._laying_flat_step: bool = False
        self._box_ids: list[int] | None = None

        # Planned joint-space waypoints
        self.scan_q: np.ndarray | None = None
        self.hover_part_q: np.ndarray | None = None
        self.above_grasp_q: np.ndarray | None = None
        self.grasp_q: np.ndarray | None = None
        self.lift_q: np.ndarray | None = None
        self.fixture_refine_q: np.ndarray | None = None
        self.place_hover_q: np.ndarray | None = None
        self.place_mid_q: np.ndarray | None = None
        self.place_q: np.ndarray | None = None
        self.retract_back_q: np.ndarray | None = None
        self.retract_q: np.ndarray | None = None

    def load(self) -> None:
        weights_dir = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        candidates = [
            weights_dir / "best.pt",
            weights_dir / "yolo" / "best.pt",
            weights_dir / "weights" / "best.pt",
        ]
        weights_path = next((p for p in candidates if p.is_file()), None)
        if weights_path is None:
            raise FileNotFoundError(
                f"YOLO11-seg weights not found in {weights_dir} (checked best.pt)"
            )

        self.kin = ArmKinematics()
        self._jt0 = np.zeros((3, self.kin.model.nv), dtype=np.float64)
        self.vision = VisionPerception(weights_path, self.kin)
        self.scan_q, _, _ = self._solve_ik_bounded(
            self.SCAN_POS, top_down_rot(self.SCAN_YAW), HOME_Q, q_pref=HOME_Q
        )

    # ------------------------------------------------------------------
    # Bounded IK & a4979fcf Safety Clamping
    # ------------------------------------------------------------------

    def _solve_ik_bounded(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_init: np.ndarray,
        q_pref: np.ndarray | None = None,
        max_iters: int = 85,
    ) -> tuple[np.ndarray, float, float]:
        """Damped least-squares IK enforcing SAFE_JOINT_LOW/HIGH (J1, J3 bounds)."""
        assert self.kin is not None
        if q_pref is None:
            q_pref = HOME_Q
        m, d = self.kin.model, self.kin.data
        q = np.clip(np.asarray(q_init, dtype=np.float64).copy(), SAFE_JOINT_LOW, SAFE_JOINT_HIGH)
        target_pos = np.asarray(target_pos, dtype=np.float64)
        target_rot = np.asarray(target_rot, dtype=np.float64)

        damping = 0.025
        I6 = np.eye(6, dtype=np.float64)
        pos_err = 1e9
        rot_err = 1e9

        for _ in range(max_iters):
            d.qpos[self.kin.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)

            cur_pos = d.site_xpos[self.kin.site_id]
            cur_rot = d.site_xmat[self.kin.site_id].reshape(3, 3)

            e_pos = target_pos - cur_pos
            e_rot = rotation_error_vec(target_rot, cur_rot)
            pos_err = float(np.linalg.norm(e_pos))
            rot_err = float(np.linalg.norm(e_rot))
            if pos_err < 5e-4 and rot_err < 5e-3:
                break

            mujoco.mj_jacSite(m, d, self.kin._jp, self.kin._jr, self.kin.site_id)
            J = np.vstack([self.kin._jp[:, self.kin.dofs], self.kin._jr[:, self.kin.dofs]])
            err = np.concatenate([e_pos, 0.6 * e_rot])

            JtJ = J.T @ J + (damping * damping) * I6
            rhs = J.T @ err + 1e-4 * (q_pref - q)
            try:
                dq = np.linalg.solve(JtJ, rhs)
            except np.linalg.LinAlgError:
                break

            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.35:
                dq *= 0.35 / step_norm
            q = np.clip(q + dq, SAFE_JOINT_LOW, SAFE_JOINT_HIGH)

        return q, pos_err, rot_err

    def _solve_top_down_min_yaw(
        self,
        target_pos: np.ndarray,
        base_yaw: float,
        q_cur: np.ndarray,
        sym_period: float = math.pi,
    ) -> tuple[np.ndarray, float, float, float]:
        """Solve top-down IK choosing `base_yaw + k * sym_period` with minimal wrist twist."""
        n_sym = max(1, int(round(2.0 * math.pi / sym_period)))
        best_q = q_cur.copy()
        best_yaw = base_yaw
        best_pe = 1e9
        best_re = 1e9
        best_cost = 1e9

        for k in range(n_sym):
            yaw = _wrap_angle(base_yaw + k * sym_period)
            R = top_down_rot(yaw)
            q_sol, pe, re = self._solve_ik_bounded(target_pos, R, q_cur, q_pref=q_cur, max_iters=75)
            if pe > 0.005 or re > 0.05:
                q_h, pe_h, re_h = self._solve_ik_bounded(target_pos, R, HOME_Q, q_pref=q_cur, max_iters=75)
                if pe_h + 0.1 * re_h < pe + 0.1 * re:
                    q_sol, pe, re = q_h, pe_h, re_h
            wrist_delta = abs(float(q_sol[5] - q_cur[5]))
            joint_dist = float(np.linalg.norm(q_sol - q_cur))
            cost = 80.0 * pe + 8.0 * re + 0.5 * wrist_delta + 0.3 * joint_dist
            if cost < best_cost:
                best_cost = cost
                best_q = q_sol
                best_yaw = yaw
                best_pe = pe
                best_re = re

        return best_q, best_yaw, best_pe, best_re

    def _solve_horizontal_bolt_pair(
        self,
        hover_pad_pos: np.ndarray,
        place_pad_pos: np.ndarray,
        q_cur: np.ndarray,
        x_up: bool = True,
        relaxed: bool = False,
        pad_off: float = CLOSED_PAD_OFFSET,
        nut_axis_vertical: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray] | None:
        """Solve collision-free horizontal-approach IK pair (hover & place) for a vertical bolt.

        `hover_pad_pos` and `place_pad_pos` are the desired 3D positions of the closed pad centre.
        Searches approach headings every 20 deg, keeping wrist links clear of the table.
        Returns `(q_hover, q_place, approach_yaw, R_horiz)` or `None` if infeasible.
        """
        assert self.kin is not None
        best_res: tuple[np.ndarray, np.ndarray, float, np.ndarray] | None = None
        best_cost = 1e9

        pe_tol, re_tol, wz_min = (0.022, 0.18, 0.065) if relaxed else (0.012, 0.10, 0.090)
        for deg in range(-180, 180, 10 if relaxed else 20):
            yaw = math.radians(deg)
            R = _horizontal_nut_rot(yaw) if nut_axis_vertical else _horizontal_bolt_rot(yaw, x_up=x_up)
            z_dir = R[:, 2]
            ee_hover = hover_pad_pos - pad_off * z_dir
            ee_place = place_pad_pos - pad_off * z_dir

            q_h, pe_h, re_h = self._solve_ik_bounded(ee_hover, R, q_cur, q_pref=q_cur, max_iters=70)
            if pe_h > 0.008 or re_h > 0.08:
                q_h2, pe_h2, re_h2 = self._solve_ik_bounded(ee_hover, R, HOME_Q, q_pref=q_cur, max_iters=70)
                if pe_h2 + 0.1 * re_h2 < pe_h + 0.1 * re_h:
                    q_h, pe_h, re_h = q_h2, pe_h2, re_h2
            if pe_h > pe_tol or re_h > re_tol:
                continue

            q_p, pe_p, re_p = self._solve_ik_bounded(ee_place, R, q_h, q_pref=q_h, max_iters=70)
            if pe_p > pe_tol or re_p > re_tol:
                continue

            min_wz = min(self.kin.min_wrist_height(q_h), self.kin.min_wrist_height(q_p))
            if min_wz < TABLE_Z + wz_min:
                continue

            dist = float(np.linalg.norm(q_h - q_cur))
            clear_pen = max(0.0, (TABLE_Z + 0.15) - min_wz) * 12.0
            cost = 60.0 * (pe_h + pe_p) + 6.0 * (re_h + re_p) + dist + clear_pen
            if cost < best_cost:
                best_cost = cost
                best_res = (q_h, q_p, yaw, R)

        return best_res

    def _box_margin_current(self) -> float:
        """Min signed distance (m) of the arm's joint origins to the safety-box planes at kin.data's pose."""
        assert self.kin is not None
        if self._box_ids is None:
            self._box_ids = [self.kin.model.body(b).id for b in SAFETY_BOX_BODIES]
        pts = self.kin.data.xpos[self._box_ids]
        return float(min(float(np.min(sign * (pts[:, ax] - bound))) for ax, bound, sign in SAFETY_BOX_PLANES))

    def _clamp_safe_step(
        self,
        q_start: np.ndarray,
        dq_raw: np.ndarray,
        speed_scale: float = 1.0,
    ) -> np.ndarray:
        """Clamp step to ±0.048 rad, J1/J3 bounds, tool0 <= 0.44 m/s, TCP/elbow <= 1.42 m/s."""
        assert self.kin is not None and self._jt0 is not None
        step_cap = MAX_JOINT_DELTA * float(np.clip(speed_scale, 0.15, 1.0))
        max_abs = float(np.max(np.abs(dq_raw)))
        if max_abs > step_cap:
            dq_c = dq_raw * (step_cap / max_abs)
        else:
            dq_c = dq_raw.copy()

        q_next = np.clip(q_start + dq_c, SAFE_JOINT_LOW, SAFE_JOINT_HIGH)
        dq_c = q_next - q_start
        if float(np.linalg.norm(dq_c)) < 1e-9:
            return np.zeros(6, dtype=np.float64)

        m, d = self.kin.model, self.kin.data
        d.qpos[self.kin.qadr] = q_next
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_jacSite(m, d, self.kin._jp, None, self.kin.site_id)
        mujoco.mj_jacBody(m, d, self.kin._je, None, self.kin.elbow_body_id)
        mujoco.mj_jacBody(m, d, self._jt0, None, self.kin.flange_body_id)

        tcp_v = float(np.linalg.norm(self.kin._jp[:, self.kin.dofs] @ dq_c)) / CONTROL_DT
        elbow_v = float(np.linalg.norm(self.kin._je[:, self.kin.dofs] @ dq_c)) / CONTROL_DT
        tool0_v = float(np.linalg.norm(self._jt0[:, self.kin.dofs] @ dq_c)) / CONTROL_DT

        if self._box_margin_current() < BOX_GUARD_MARGIN:
            m_next = self._box_margin_current()
            d.qpos[self.kin.qadr] = q_start
            mujoco.mj_kinematics(m, d)
            if m_next < self._box_margin_current():
                return np.zeros(6, dtype=np.float64)

        tool0_cap = TOOL0_SPEED_CAP * float(np.clip(speed_scale, 0.25, 1.0))
        q_meas_last = getattr(self, "_q_meas", None)
        if q_meas_last is not None and self.state not in PRESS_STATES:
            lead_v = float(np.linalg.norm(self._jt0[:, self.kin.dofs] @ (q_start - q_meas_last))) / CONTROL_DT
            tool0_cap = max(0.05, tool0_cap - LEAD_CATCHUP_FRAC * lead_v)
        ratio = max(
            tool0_v / tool0_cap,
            tcp_v / TCP_SPEED_CAP,
            elbow_v / ELBOW_SPEED_CAP,
        )
        if ratio > 1.0:
            dq_c = dq_c / ratio
        return dq_c

    # ------------------------------------------------------------------
    # Schema v3 Action Chunk Builders
    # ------------------------------------------------------------------

    def _make_chunk_toward(
        self,
        q_goal: np.ndarray,
        gripper: float,
        max_steps: int = 8,
        speed_scale: float = 1.0,
    ) -> dict[str, Any]:
        g = float(np.clip(gripper, 0.0, 1.0))
        actions: list[dict[str, Any]] = []
        n_max = max(1, min(int(max_steps), MAX_CHUNK_LEN))

        for _ in range(n_max):
            diff = q_goal - self.q_target
            if float(np.max(np.abs(diff))) < 1e-4:
                if not actions:
                    actions.append(
                        {"type": "joint_delta", "values": [0.0] * 6, "gripper": g}
                    )
                break
            dq = self._clamp_safe_step(self.q_target, diff, speed_scale=speed_scale)
            self.q_target = np.clip(self.q_target + dq, SAFE_JOINT_LOW, SAFE_JOINT_HIGH)
            actions.append(
                {
                    "type": "joint_delta",
                    "values": [float(v) for v in dq],
                    "gripper": g,
                }
            )
            if float(np.max(np.abs(q_goal - self.q_target))) < 1e-4:
                break

        self.gripper_target = g
        self.state_steps += len(actions)
        return {"type": "action_chunk", "actions": actions}

    def _make_hold_chunk(self, gripper: float, steps: int = 8) -> dict[str, Any]:
        g = float(np.clip(gripper, 0.0, 1.0))
        n = max(1, min(int(steps), MAX_CHUNK_LEN))
        self.gripper_target = g
        self.state_steps += n
        return {
            "type": "action_chunk",
            "actions": [
                {"type": "joint_delta", "values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "gripper": g}
                for _ in range(n)
            ],
        }

    def _arrived(
        self,
        q_goal: np.ndarray,
        q_meas: np.ndarray,
        tol_target: float = 0.006,
        tol_meas: float = 0.030,
        max_steps: int = 120,
    ) -> bool:
        err_t = float(np.max(np.abs(q_goal - self.q_target)))
        err_m = float(np.max(np.abs(q_goal - q_meas)))
        return (err_t < tol_target and err_m < tol_meas) or self.state_steps > max_steps

    def _set_state(self, new_state: str) -> None:
        self.state = new_state
        self.state_steps = 0

    # ------------------------------------------------------------------
    # Active Goal & Wrist-Camera Visual Servo Helpers
    # ------------------------------------------------------------------

    def _active_goal(self) -> GoalNode | None:
        if self.goal_graph is None or self.goal_idx >= len(self.goal_graph):
            return None
        return self.goal_graph[self.goal_idx]

    def _is_decoy_or_keepout(self, xy: np.ndarray) -> bool:
        if self.goal_graph is None:
            return False
        for dxy in self.goal_graph.decoys_xy:
            if float(np.linalg.norm(xy - dxy)) < 0.040:
                return True
        for kxy in self.goal_graph.keepout_xy:
            if float(np.linalg.norm(xy - kxy)) < 0.040:
                return True
        return False

    def _relabel_nut_by_size(self, part: Part3D) -> None:
        """Fix M24/M30/M36 nut class from the wrist-measured across-flats when the goal seat follows the nut's size."""
        af = getattr(self, "_nut_af_est", None)
        if af is None:
            return
        nuts = [n for n, sp in PART_SPECS.items() if sp.get("kind") == "nut"]
        best = min(nuts, key=lambda n: abs(af - float(PART_SPECS[n]["across_flats"])))
        cur_err = abs(af - float(PART_SPECS[part.cls_name]["across_flats"]))
        best_err = abs(af - float(PART_SPECS[best]["across_flats"]))
        if os.environ.get("RC_DEBUG_NUT"):
            print(f"  NUTSIZE af={af * 1000:.1f}mm cls={part.cls_name} best={best}")
        if best == part.cls_name or cur_err - best_err < 0.003:
            return
        if re.search(r"m(24|30|36)\s*nut|nut\W{0,3}m(24|30|36)|(24|30|36)\s*mm\s*nut", self._instruction.lower()):
            return
        goal = self._active_goal()
        old = part.cls_name
        part.cls_name = best
        if goal is not None and goal.part_cls == old:
            goal.part_cls = best
            if goal.seat_id == PART_SPECS[old].get("default_seat"):
                goal.seat_id = str(PART_SPECS[best]["default_seat"])
        print(f"  NUTRELABEL {old}->{best} af={af * 1000:.1f}mm seat={None if goal is None else goal.seat_id}")

    def _wrist_refine_part(
        self,
        images_b64: dict[str, str],
        q_meas: np.ndarray,
        prev_part: Part3D,
    ) -> Part3D:
        """Run 1.5 ms wrist-only YOLO and re-project part XY & principal-axis yaw."""
        assert self.vision is not None
        if "wrist" not in images_b64:
            return prev_part
        dets = self.vision.detect_views({"wrist": images_b64["wrist"]}, conf=0.18)
        parts = self.vision.estimate_parts_3d(dets, q_meas, self.fixture_pose)
        prev_kind = PART_SPECS[prev_part.cls_name]["kind"]
        same = [
            p for p in parts
            if p.cls_name == prev_part.cls_name or (prev_kind == "nut" and PART_SPECS.get(p.cls_name, {}).get("kind") == "nut")
        ]
        if not same:
            return prev_part
        refined = min(same, key=lambda p: float(np.linalg.norm(p.pos[:2] - prev_part.pos[:2])))
        if float(np.linalg.norm(refined.pos[:2] - prev_part.pos[:2])) > 0.095:
            return prev_part
        if prev_kind == "nut" and refined.cls_name != prev_part.cls_name:
            refined.cls_name = prev_part.cls_name
        if PART_SPECS[refined.cls_name]["kind"] == "nut":
            hex_yaw = self._wrist_nut_flat_yaw(dets.get("wrist", []), q_meas, refined)
            if hex_yaw is not None:
                if os.environ.get("RC_DEBUG_NUT"):
                    print(f"  NUTYAW {refined.cls_name} pca={refined.yaw:.3f} hex={hex_yaw:.3f}")
                refined.yaw = hex_yaw
            self._relabel_nut_by_size(refined)
        # Preserve standing flag from 3-view side-aspect detection (top-down wrist can't see side height)
        if prev_part.standing:
            refined.standing = True
            refined.pos[2] = prev_part.pos[2]
        return refined

    def _wrist_nut_flat_yaw(self, wrist_dets: list, q_meas: np.ndarray, part: Part3D) -> float | None:
        """Yaw of a nut flat normal (mod pi/3) from the 6-fold symmetry of its wrist mask outline."""
        assert self.vision is not None
        self._nut_on_edge = False
        self._nut_af_est = None
        cam = self.vision.kin.wrist_camera(q_meas)
        z_plane = TABLE_Z + 2.0 * float(PART_SPECS[part.cls_name]["radius_z"])
        best = None
        for d in wrist_dets:
            if d.cls_name not in PART_SPECS or PART_SPECS[d.cls_name]["kind"] != "nut" or d.clipped:
                continue
            p3 = cam.intersect_z_plane(d.centroid_uv[0], d.centroid_uv[1], z_plane)
            if p3 is None:
                continue
            dist = float(np.linalg.norm(p3[:2] - part.pos[:2]))
            if dist < 0.03 and (best is None or dist < best[0]):
                best = (dist, d)
        if best is None:
            if os.environ.get("RC_DEBUG_NUT"):
                print("  NUTYAW none:", [(d.cls_name, d.clipped, d.centroid_uv, d.mask.shape) for d in wrist_dets], part.pos.tolist())
            return None
        cnts, _ = cv2.findContours(best[1].mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None
        cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2)
        if len(cnt) < 24:
            return None
        cnt = cnt[np.linspace(0, len(cnt) - 1, min(len(cnt), 240)).astype(int)]
        xy = []
        for u, v in cnt:
            q = cam.intersect_z_plane(float(u), float(v), z_plane)
            if q is not None:
                xy.append(q[:2])
        if len(xy) < 24:
            return None
        xy = np.asarray(xy)
        (_, _), (rw, rh), rang = cv2.minAreaRect(xy.astype(np.float32) * 1000.0)
        self._nut_on_edge = min(rw, rh) < NUT_ON_EDGE_ASPECT * max(rw, rh)
        short_ang = math.radians(rang) + (0.0 if rw < rh else 0.5 * math.pi)
        self._nut_axis_yaw = _wrap_angle(short_ang)
        if not self._nut_on_edge:
            self._nut_af_est = math.sqrt(2.0 * abs(float(cv2.contourArea(xy.astype(np.float32)))) / math.sqrt(3.0))
        if os.environ.get("RC_DEBUG_NUT"):
            print(f"  NUTRECT w={rw:.1f} h={rh:.1f} ang={rang:.1f} on_edge={self._nut_on_edge} axis={self._nut_axis_yaw:.3f}")
        rel = xy - xy.mean(axis=0)
        th = np.arctan2(rel[:, 1], rel[:, 0])
        r = np.linalg.norm(rel, axis=1)
        z = np.sum((r - r.mean()) * np.exp(6j * th))
        if abs(z) < 1e-6 * len(r):
            return None
        corner = float(np.angle(z)) / 6.0
        return _wrap_angle(corner + math.pi / 6.0)

    def _wrist_refine_standing_bolt_xy(
        self,
        images_b64: dict[str, str],
        q_meas: np.ndarray,
        bolt_cls: str,
        approx_xy: np.ndarray,
    ) -> np.ndarray:
        """Project wrist-camera mask of standing bolt onto mid/upper shank Z for exact XY."""
        assert self.vision is not None and self.kin is not None
        if "wrist" not in images_b64:
            return approx_xy
        dets = self.vision.detect_views({"wrist": images_b64["wrist"]}, conf=0.18)
        w_cam = self.kin.wrist_camera(q_meas)
        spec = PART_SPECS.get(bolt_cls, {})
        z_plane = TABLE_Z + float(spec.get("head_k", 0.018)) + 0.65 * float(spec.get("shank_l", 0.10))

        best_xy = approx_xy
        best_d = 0.060
        for d in dets.get("wrist", ()):
            if d.cls_name != bolt_cls:
                continue
            p3 = w_cam.intersect_z_plane(d.centroid_uv[0], d.centroid_uv[1], z_plane)
            if p3 is None:
                continue
            dist = float(np.linalg.norm(p3[:2] - approx_xy))
            if dist < best_d:
                best_d = dist
                best_xy = p3[:2].copy()
        return best_xy

    def _wrist_refine_fixture_pose(
        self,
        images_b64: dict[str, str],
        q_meas: np.ndarray,
    ) -> bool:
        """Refine `self.fixture_pose` from wrist camera mask if unoccluded and consistent."""
        assert self.vision is not None
        if "wrist" not in images_b64:
            return False
        dets = self.vision.detect_views({"wrist": images_b64["wrist"]}, conf=0.25)
        f_dets = [d for d in dets.get("wrist", ()) if d.cls_name == "fixture" and d.area >= 2500.0]
        if not f_dets:
            return False
        cand = self.vision.estimate_fixture_pose(dets, q_meas, prior=self.fixture_pose)
        dxy = math.hypot(cand.x - self.fixture_pose.x, cand.y - self.fixture_pose.y)
        dyaw = abs(_wrap_angle(cand.yaw - self.fixture_pose.yaw))
        if dxy <= 0.030 and dyaw <= math.radians(10.0):
            self.fixture_pose = cand
            self._fixture_wrist_refined = True
            return True
        return False

    # ------------------------------------------------------------------
    # Grasp & Placement Motion Planning (ported from expert.py geometry)
    # ------------------------------------------------------------------

    def _plan_hover_part(self, part: Part3D, q_cur: np.ndarray) -> bool:
        """Compute top-down hover pose ~12 cm above `part` for wrist-camera look-move-look."""
        spec = PART_SPECS[part.cls_name]
        kind = spec["kind"]
        px, py = float(part.pos[0]), float(part.pos[1])

        if kind == "washer":
            hover_z = TABLE_Z + PAD_TIP_OFFSET_WASHER + 0.135
            base_fy = 0.0
            sym = math.pi / 2.0
        elif kind == "bolt" and part.standing:
            bolt_h = float(spec["head_k"]) + float(spec["shank_l"])
            hover_z = max(HIGH_TRANSIT_EE_Z, TABLE_Z + bolt_h + PAD_TIP_OFFSET_CLOSED + 0.08)
            base_fy = 0.0
            sym = math.pi
        else:
            hover_z = TABLE_Z + PAD_TIP_OFFSET_CLOSED + 0.135
            base_fy = _wrap_angle(part.yaw - 0.5 * math.pi) if kind == "bolt" else part.yaw
            sym = math.pi / 3.0 if kind == "nut" else math.pi

        q_hov, _, pe, _ = self._solve_top_down_min_yaw(
            np.array([px, py, hover_z], dtype=np.float64), base_fy, q_cur, sym_period=sym
        )
        if pe > 0.025:
            return False
        self.hover_part_q = q_hov
        return True

    def _plan_grasp(self, goal: GoalNode, part: Part3D, q_cur: np.ndarray) -> bool:
        """Compute exact grasp & lift IK from wrist-refined `part` pose."""
        spec = PART_SPECS[part.cls_name]
        kind = spec["kind"]
        retry_drop = RETRY_DROP_STEP * self.retries

        self._laying_flat_step = False
        self._bolt_was_standing = False
        self._grasp_axial_off = 0.0
        self._head_in_ee_x = 1.0
        self._hold_depth = CLOSED_PAD_OFFSET
        self._lay_nut = False

        seat_kind = FIXTURE_SEATS_LOCAL.get(goal.seat_id, {}).get("kind", "")
        need_vertical_insert = (kind == "bolt" and seat_kind == "hole_vertical")
        need_tray_standing = (kind == "bolt" and goal.seat_id == "tray" and goal.pose == "standing")

        px, py = float(part.pos[0]), float(part.pos[1])

        if kind == "bolt":
            if part.standing:
                self._bolt_was_standing = True
                if need_vertical_insert:
                    self._laying_flat_step = True
                base_fy = 0.0
                # Grasp mid-shank of standing bolt
                mid_z = TABLE_Z + float(spec["head_k"]) + 0.5 * float(spec["shank_l"])
                grasp_ee_z = max(
                    mid_z + CLOSED_PAD_OFFSET - retry_drop,
                    TABLE_Z + PAD_TIP_OFFSET_CLOSED + 0.008,
                )
                gx, gy = px, py
                above_z = max(HIGH_TRANSIT_EE_Z, grasp_ee_z + 0.12)
                q_above, fy_chosen, pe1, _ = self._solve_top_down_min_yaw(
                    np.array([gx, gy, above_z], dtype=np.float64), base_fy, q_cur, sym_period=math.pi
                )
                R_grasp = top_down_rot(fy_chosen)
                q_grasp, pe2, _ = self._solve_ik_bounded(
                    np.array([gx, gy, grasp_ee_z], dtype=np.float64), R_grasp, q_above, q_pref=q_above
                )
                q_lift, _, _ = self._solve_ik_bounded(
                    np.array([gx, gy, above_z], dtype=np.float64), R_grasp, q_grasp, q_pref=q_above
                )
            else:
                bolt_len = float(spec["length"])
                if need_vertical_insert:
                    # Grasp toward head so ~85% of shank hangs cleanly below fingers
                    axial_off = 0.18 * bolt_len
                elif need_tray_standing:
                    # Grasp toward shank tip so bolt head hangs cleanly below fingers
                    axial_off = -0.25 * bolt_len
                else:
                    axial_off = 0.0
                self._grasp_axial_off = axial_off
                self._hold_depth = LYING_BOLT_HOLD_DEPTH

                gx = px + axial_off * math.cos(part.yaw)
                gy = py + axial_off * math.sin(part.yaw)
                grasp_ee_z = max(
                    TABLE_Z + PAD_TIP_OFFSET_CLOSED + 0.003 - retry_drop,
                    TABLE_Z + float(spec["radius_z"]) + CLOSED_PAD_OFFSET + 0.018 - retry_drop,
                    TABLE_Z + PAD_TIP_OFFSET_CLOSED - 0.003,
                )
                if float(part.pos[2]) > TABLE_Z + float(spec["radius_z"]) + 0.008:
                    grasp_ee_z = max(grasp_ee_z, float(part.pos[2]) + CLOSED_PAD_OFFSET + 0.004 - retry_drop)
                base_fy = _wrap_angle(part.yaw - 0.5 * math.pi)
                q_above, fy_chosen, pe1, _ = self._solve_top_down_min_yaw(
                    np.array([gx, gy, grasp_ee_z + 0.12], dtype=np.float64),
                    base_fy,
                    q_cur,
                    sym_period=math.pi,
                )
                # Track whether +X_ee points toward bolt head (+1) or shank tip (-1)
                self._head_in_ee_x = 1.0 if math.cos(fy_chosen - base_fy) >= 0.0 else -1.0
                R_grasp = top_down_rot(fy_chosen)
                q_grasp, pe2, _ = self._solve_ik_bounded(
                    np.array([gx, gy, grasp_ee_z], dtype=np.float64), R_grasp, q_above, q_pref=q_above
                )
                q_lift, _, _ = self._solve_ik_bounded(
                    np.array([gx, gy, HIGH_TRANSIT_EE_Z], dtype=np.float64),
                    R_grasp,
                    q_grasp,
                    q_pref=q_above,
                )

        elif kind == "nut" and LAY_EDGE_NUTS and getattr(self, "_nut_on_edge", False) and goal.seat_id != "tray":
            self._laying_flat_step = True
            self._lay_nut = True
            grasp_ee_z = max(
                TABLE_Z + 0.5 * float(spec["across_flats"]) + CLOSED_PAD_OFFSET - retry_drop,
                TABLE_Z + PAD_TIP_OFFSET_CLOSED + 0.006,
            )
            q_above, fy_chosen, pe1, _ = self._solve_top_down_min_yaw(
                np.array([px, py, grasp_ee_z + 0.12], dtype=np.float64),
                self._nut_axis_yaw,
                q_cur,
                sym_period=math.pi,
            )
            R_grasp = top_down_rot(fy_chosen)
            q_grasp, pe2, _ = self._solve_ik_bounded(
                np.array([px, py, grasp_ee_z], dtype=np.float64), R_grasp, q_above, q_pref=q_above
            )
            q_lift, _, _ = self._solve_ik_bounded(
                np.array([px, py, HIGH_TRANSIT_EE_Z], dtype=np.float64), R_grasp, q_grasp, q_pref=q_above
            )

        elif kind == "nut":
            grasp_ee_z = max(
                TABLE_Z + PAD_TIP_OFFSET_CLOSED + 0.004 - retry_drop,
                TABLE_Z + PAD_TIP_OFFSET_CLOSED - 0.003,
            )
            q_above, fy_chosen, pe1, _ = self._solve_top_down_min_yaw(
                np.array([px, py, grasp_ee_z + 0.12], dtype=np.float64),
                part.yaw,
                q_cur,
                sym_period=math.pi / 3.0,
            )
            R_grasp = top_down_rot(fy_chosen)
            q_grasp, pe2, _ = self._solve_ik_bounded(
                np.array([px, py, grasp_ee_z], dtype=np.float64), R_grasp, q_above, q_pref=q_above
            )
            q_lift, _, _ = self._solve_ik_bounded(
                np.array([px, py, HIGH_TRANSIT_EE_Z], dtype=np.float64),
                R_grasp,
                q_grasp,
                q_pref=q_above,
            )

        else:  # washer (exact 5 mm flat washer grasp from expert.py)
            grasp_ee_z = max(
                TABLE_Z + PAD_TIP_OFFSET_WASHER + 0.0018 - retry_drop,
                TABLE_Z + PAD_TIP_OFFSET_WASHER - 0.004,
            )
            above_z = max(grasp_ee_z + 0.12, TABLE_Z + PAD_TIP_OFFSET_WASHER + 0.12)
            lift_z = max(HIGH_TRANSIT_EE_Z, grasp_ee_z + 0.22)
            q_above, fy_chosen, pe1, _ = self._solve_top_down_min_yaw(
                np.array([px, py, above_z], dtype=np.float64),
                0.0,
                q_cur,
                sym_period=math.pi / 2.0,
            )
            R_grasp = top_down_rot(fy_chosen)
            q_grasp, pe2, _ = self._solve_ik_bounded(
                np.array([px, py, grasp_ee_z], dtype=np.float64), R_grasp, q_above, q_pref=q_above
            )
            q_lift, _, _ = self._solve_ik_bounded(
                np.array([px, py, lift_z], dtype=np.float64), R_grasp, q_grasp, q_pref=q_above
            )

        if pe1 > 0.025 or pe2 > 0.025:
            return False

        self._fy_grasp = fy_chosen
        self.above_grasp_q = q_above
        self.grasp_q = q_grasp
        self.lift_q = q_lift
        return True

    def _plan_place(self, goal: GoalNode, q_cur: np.ndarray) -> bool:
        """Compute placement waypoints for all 6 task patterns using current `fixture_pose`."""
        spec = PART_SPECS[goal.part_cls]
        kind = spec["kind"]
        self.place_mid_q = None
        self.retract_back_q = None

        # 0. Special recovery: lay a standing bolt flat on a clear table spot before bore insertion
        if self._laying_flat_step:
            res = None
            tries = (
                [((0.72, -0.26), 0.045, False)]
                if not self._lay_nut
                else [((x, y), z, True) for z in (0.05, 0.07) for (x, y) in ((0.72, -0.26), (0.62, -0.30), (0.78, -0.10), (0.55, -0.35))]
            )
            for (dx, dy), dz, rel in tries:
                hover_pad = np.array([dx, dy, TABLE_Z + 0.14], dtype=np.float64)
                place_pad = np.array([dx, dy, TABLE_Z + dz], dtype=np.float64)
                res = self._solve_horizontal_bolt_pair(
                    hover_pad, place_pad, q_cur, x_up=True, relaxed=rel, nut_axis_vertical=self._lay_nut
                )
                if res is not None:
                    break
            if res is not None:
                q_h, q_p, _, _ = res
                self.place_hover_q = q_h
                self.place_q = q_p
                self.retract_q = q_cur.copy()
                return True
            if os.environ.get("RC_DEBUG_NUT"):
                print("  LAYFLAT IK failed lay_nut=", self._lay_nut)
            self._laying_flat_step = False

        # 1. Washer onto standing bolt (off-fixture, with keepout clearance)
        if not goal.seat_id and goal.on_part_cls:
            base_xy = self.base_bolt_xy if self.base_bolt_xy is not None else goal.base_hint_xy
            if base_xy is None:
                return False
            bx, by = float(base_xy[0]), float(base_xy[1])
            bolt_spec = PART_SPECS.get(goal.on_part_cls, PART_SPECS["bolt_m30x100"])
            head_k = float(bolt_spec["head_k"])
            shank_l = float(bolt_spec["shank_l"])
            washer_h = float(spec.get("height", 0.005))
            washer_z_off = PAD_TIP_OFFSET_WASHER - 0.5 * washer_h

            tip_z_b = TABLE_Z + head_k + shank_l
            under_z_b = TABLE_Z + head_k

            ee_high_z = max(HIGH_TRANSIT_EE_Z, tip_z_b + 0.060 + washer_z_off)
            ee_mid_z = tip_z_b + 0.020 + washer_z_off
            ee_drop_z = under_z_b + 0.024 + washer_z_off

            q_high, fy_p, _, _ = self._solve_top_down_min_yaw(
                np.array([bx, by, ee_high_z], dtype=np.float64),
                self._fy_grasp,
                q_cur,
                sym_period=math.pi,
            )
            R_place = top_down_rot(fy_p)
            q_mid, _, _ = self._solve_ik_bounded(
                np.array([bx, by, ee_mid_z], dtype=np.float64), R_place, q_high, q_pref=q_high
            )
            q_drop, _, _ = self._solve_ik_bounded(
                np.array([bx, by, ee_drop_z], dtype=np.float64), R_place, q_mid, q_pref=q_mid
            )
            self.place_hover_q = q_high
            self.place_mid_q = q_mid
            self.place_q = q_drop
            self.retract_q = q_high.copy()
            return True

        # 2. Fixture-based seats
        seat = FIXTURE_SEATS_LOCAL.get(goal.seat_id, FIXTURE_SEATS_LOCAL["tray"])
        seat_xy = self.fixture_pose.to_world(seat["xy"])
        sx, sy = float(seat_xy[0]), float(seat_xy[1])
        seat_kind = seat["kind"]

        # 2a. Tray (standard drop OR stand bolt on head in tray)
        if seat_kind == "tray":
            if kind == "bolt" and goal.pose == "standing":
                bolt_len = float(spec["length"])
                if self._bolt_was_standing:
                    ee_above_z = HIGH_TRANSIT_EE_Z
                    ee_place_z = TABLE_Z + FIXTURE_TRAY_FLOOR_Z + 0.5 * bolt_len + CLOSED_PAD_OFFSET + 0.005
                    q_above, fy_p, _, _ = self._solve_top_down_min_yaw(
                        np.array([sx, sy, ee_above_z], dtype=np.float64),
                        self._fy_grasp,
                        q_cur,
                        sym_period=math.pi,
                    )
                    R_place = top_down_rot(fy_p)
                    q_place, _, _ = self._solve_ik_bounded(
                        np.array([sx, sy, ee_place_z], dtype=np.float64),
                        R_place,
                        q_above,
                        q_pref=q_above,
                    )
                    self.place_hover_q = q_above
                    self.place_q = q_place
                    self.retract_q = q_above.copy()
                    return True

                # Lying bolt grasped toward shank tip -> rotate head DOWN (+head_dir = [0, 0, -1])
                x_up_for_head_down = self._head_in_ee_x < 0.0
                # Distance from pad centre down to bottom of bolt head
                dist_to_head_bottom = 0.42 * bolt_len - self._grasp_axial_off
                place_pad_z = TABLE_Z + FIXTURE_TRAY_FLOOR_Z + dist_to_head_bottom + 0.004
                hover_pad_z = place_pad_z + 0.095

                res = None
                for relaxed in (False, True):
                    res = self._solve_horizontal_bolt_pair(
                        np.array([sx, sy, hover_pad_z], dtype=np.float64),
                        np.array([sx, sy, place_pad_z], dtype=np.float64),
                        q_cur,
                        x_up=x_up_for_head_down,
                        relaxed=relaxed,
                    )
                    if res is not None:
                        break
                if res is None:
                    print(f"[v3] stand-in-tray: no horizontal IK at tray ({sx:.3f},{sy:.3f}) x_up={x_up_for_head_down}", flush=True)
                if res is not None:
                    q_h, q_p, _, R_horiz = res
                    ee_place = np.array([sx, sy, place_pad_z], dtype=np.float64) - CLOSED_PAD_OFFSET * R_horiz[:, 2]
                    # Back out along -Z_ee + up slightly so open fingers don't tip standing bolt
                    ee_back = ee_place - 0.055 * R_horiz[:, 2] + np.array([0.0, 0.0, 0.015])
                    q_back, _, _ = self._solve_ik_bounded(ee_back, R_horiz, q_p, q_pref=q_p)
                    self.place_hover_q = q_h
                    self.place_q = q_p
                    self.retract_back_q = q_back
                    self.retract_q = q_h.copy()
                    return True

            # Standard tray drop
            desired_fy = self.fixture_pose.yaw if kind == "bolt" else self._fy_grasp
            pad_off = PAD_TIP_OFFSET_WASHER if kind == "washer" else PAD_TIP_OFFSET_CLOSED
            above_z = max(HIGH_TRANSIT_EE_Z, TABLE_Z + FIXTURE_BLOCK_TOP_Z + 0.08 + pad_off)
            place_z = TABLE_Z + FIXTURE_TRAY_FLOOR_Z + 0.032 + pad_off

            q_above, fy_p, _, _ = self._solve_top_down_min_yaw(
                np.array([sx, sy, above_z], dtype=np.float64),
                desired_fy,
                q_cur,
                sym_period=math.pi,
            )
            R_place = top_down_rot(fy_p)
            q_place, _, _ = self._solve_ik_bounded(
                np.array([sx, sy, place_z], dtype=np.float64), R_place, q_above, q_pref=q_above
            )
            self.place_hover_q = q_above
            self.place_q = q_place
            self.retract_q = q_above.copy()
            return True

        # 2b. Hex pocket (nut flats aligned mod pi/3 to pocket flats)
        if seat_kind == "hex_pocket":
            desired_fy = _wrap_angle(self.fixture_pose.yaw + 0.5 * math.pi)
            above_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + 0.11 + PAD_TIP_OFFSET_CLOSED
            hover_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + 0.028 + PAD_TIP_OFFSET_CLOSED
            # Keep fingertips right above block top while nut bottom enters chamfered pocket
            place_z = max(
                TABLE_Z + float(seat["floor_z"]) + PAD_TIP_OFFSET_CLOSED + 0.008,
                TABLE_Z + FIXTURE_BLOCK_TOP_Z + PAD_TIP_OFFSET_CLOSED - 0.001,
            )

            q_above, fy_p, _, _ = self._solve_top_down_min_yaw(
                np.array([sx, sy, above_z], dtype=np.float64),
                desired_fy,
                q_cur,
                sym_period=math.pi / 3.0,
            )
            R_place = top_down_rot(fy_p)
            q_hover, _, _ = self._solve_ik_bounded(
                np.array([sx, sy, hover_z], dtype=np.float64), R_place, q_above, q_pref=q_above
            )
            q_place, _, _ = self._solve_ik_bounded(
                np.array([sx, sy, place_z], dtype=np.float64), R_place, q_hover, q_pref=q_hover
            )
            self.place_hover_q = q_above
            self.place_mid_q = q_hover
            self.place_q = q_place
            self.retract_q = q_above.copy()
            return True

        # 2c. Vertical bore (washer flat over bore OR vertical bolt insertion)
        if seat_kind == "hole_vertical":
            if kind == "washer":
                above_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + 0.10 + PAD_TIP_OFFSET_WASHER
                hover_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + 0.025 + PAD_TIP_OFFSET_WASHER
                place_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + PAD_TIP_OFFSET_WASHER + 0.0015

                q_above, fy_p, _, _ = self._solve_top_down_min_yaw(
                    np.array([sx, sy, above_z], dtype=np.float64),
                    self._fy_grasp,
                    q_cur,
                    sym_period=math.pi,
                )
                R_place = top_down_rot(fy_p)
                q_hover, _, _ = self._solve_ik_bounded(
                    np.array([sx, sy, hover_z], dtype=np.float64), R_place, q_above, q_pref=q_above
                )
                q_place, _, _ = self._solve_ik_bounded(
                    np.array([sx, sy, place_z], dtype=np.float64), R_place, q_hover, q_pref=q_hover
                )
                self.place_hover_q = q_above
                self.place_mid_q = q_hover
                self.place_q = q_place
                self.retract_q = q_above.copy()
                return True

            # Vertical bolt insertion (head UP, optionally through a washer)
            bolt_len = float(spec["length"])
            head_k = float(spec["head_k"])
            washer_h = float(PART_SPECS[goal.on_part_cls]["height"]) if goal.on_part_cls in PART_SPECS else 0.0

            d_under = max(0.004, 0.42 * bolt_len - head_k - self._grasp_axial_off)
            d_tip = 0.58 * bolt_len + self._grasp_axial_off

            hover_pad_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + washer_h + d_tip + 0.022
            insert_pad_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + washer_h + max(0.016 - d_under, 0.014)
            x_up = self._head_in_ee_x >= 0.0

            res = self._solve_horizontal_bolt_pair(
                np.array([sx, sy, hover_pad_z], dtype=np.float64),
                np.array([sx, sy, insert_pad_z], dtype=np.float64),
                q_cur,
                x_up=x_up,
                pad_off=self._hold_depth,
            )
            if res is not None:
                q_h, q_p, _, R_horiz = res
                ee_ins = np.array([sx, sy, insert_pad_z], dtype=np.float64) - self._hold_depth * R_horiz[:, 2]
                ee_back = ee_ins - 0.050 * R_horiz[:, 2] + np.array([0.0, 0.0, 0.050])
                q_back, _, _ = self._solve_ik_bounded(ee_back, R_horiz, q_p, q_pref=q_h)
                self.place_hover_q = q_h
                self.place_q = q_p
                self.retract_back_q = q_back
                self.retract_q = q_h.copy()
                return True

            # Fallback top-down drop if horizontal IK failed
            above_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + 0.12 + CLOSED_PAD_OFFSET
            drop_z = TABLE_Z + FIXTURE_BLOCK_TOP_Z + 0.05 + CLOSED_PAD_OFFSET
            q_above, fy_p, _, _ = self._solve_top_down_min_yaw(
                np.array([sx, sy, above_z], dtype=np.float64), 0.0, q_cur, sym_period=math.pi
            )
            R_place = top_down_rot(fy_p)
            q_place, _, _ = self._solve_ik_bounded(
                np.array([sx, sy, drop_z], dtype=np.float64), R_place, q_above, q_pref=q_above
            )
            self.place_hover_q = q_above
            self.place_q = q_place
            self.retract_q = q_above.copy()
            return True

        return False

    # ------------------------------------------------------------------
    # Main Control Entry Point: Policy.act(obs)
    # ------------------------------------------------------------------

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        assert self.kin is not None and self.vision is not None

        ep_id = str(obs.get("episode_id", ""))
        step = int(obs.get("step", 0))

        # Idempotent cache for identical (episode_id, step) re-queries
        key = (ep_id, step)
        if self._last_step_key == key and self._last_action is not None:
            return self._last_action

        # Reset episode state on new episode or step 0
        if ep_id != self._episode_id or step == 0:
            self._reset_episode_state()
            self._episode_id = ep_id
            self.scan_q, _, _ = self._solve_ik_bounded(
                self.SCAN_POS, top_down_rot(self.SCAN_YAW), HOME_Q, q_pref=HOME_Q
            )

        proprio = obs.get("proprio", {})
        q_meas = np.asarray(proprio.get("joint_pos", HOME_Q), dtype=np.float64)
        self._q_meas = q_meas
        gripper_meas = float(proprio.get("gripper", 1.0))
        images_b64: dict[str, str] = obs.get("images", {})
        goal_b64: dict[str, str] = obs.get("goal", {})
        instruction = str(obs.get("instruction", ""))
        self._instruction = instruction

        # Run YOLO on goal views once per episode
        if self.goal_dets is None and goal_b64:
            self.goal_dets = self.vision.detect_views(goal_b64, conf=0.22)

        action = self._step_fsm(
            q_meas=q_meas,
            gripper_meas=gripper_meas,
            images_b64=images_b64,
            instruction=instruction,
        )

        self._last_step_key = key
        self._last_action = action
        return action

    def _step_fsm(
        self,
        q_meas: np.ndarray,
        gripper_meas: float,
        images_b64: dict[str, str],
        instruction: str,
    ) -> dict[str, Any]:
        assert self.kin is not None and self.vision is not None

        # 1. Move to overhead scan pose
        if self.state == "SCAN_MOVE":
            assert self.scan_q is not None
            if self._arrived(self.scan_q, q_meas, tol_target=0.015, tol_meas=0.04):
                self._set_state("SCAN_PERCEIVE")
            else:
                return self._make_chunk_toward(self.scan_q, gripper=1.0, max_steps=12, speed_scale=1.0)

        # 2. Perceive workspace, build GoalGraph (purely from goal images + instruction), plan hover
        if self.state == "SCAN_PERCEIVE":
            cur_dets = self.vision.detect_views(images_b64, conf=0.20)
            if not self._fixture_wrist_refined:
                self.fixture_pose = self.vision.estimate_fixture_pose(
                    cur_dets, q_meas, prior=self.fixture_pose
                )
            cur_parts = self.vision.estimate_parts_3d(cur_dets, q_meas, self.fixture_pose)

            if self.goal_graph is None:
                if self.goal_dets is not None:
                    self.goal_parts = self.vision.estimate_parts_3d(
                        self.goal_dets, HOME_Q, self.fixture_pose
                    )
                self.goal_graph = build_goal_graph(
                    instruction=instruction,
                    cur_parts=cur_parts,
                    goal_parts=self.goal_parts,
                    fixture_pose=self.fixture_pose,
                    goal_dets=self.goal_dets,
                )

            goal = self._active_goal()
            if goal is None:
                self._set_state("HOLD")
                return self._make_hold_chunk(gripper=1.0, steps=12)

            # Update standing base bolt XY for washer-onto-standing-bolt tasks
            if not goal.seat_id and goal.on_part_cls:
                base_cands = [p for p in cur_parts if p.cls_name == goal.on_part_cls]
                if base_cands:
                    if goal.base_hint_xy is not None:
                        b_part = min(
                            base_cands,
                            key=lambda p: float(np.linalg.norm(p.pos[:2] - goal.base_hint_xy)),
                        )
                    else:
                        b_part = max(base_cands, key=lambda p: p.conf)
                    self.base_bolt_xy = b_part.pos[:2].copy()
                elif goal.base_hint_xy is not None:
                    self.base_bolt_xy = goal.base_hint_xy.copy()

            # Locate target part (preferring off-fixture and excluding decoys/keepout)
            matches = [
                p
                for p in cur_parts
                if p.cls_name == goal.part_cls
                and not self.fixture_pose.is_on_fixture(p.pos[:2], margin=0.01)
                and not self._is_decoy_or_keepout(p.pos[:2])
            ]
            if not matches:
                matches = [
                    p
                    for p in cur_parts
                    if p.cls_name == goal.part_cls and not self._is_decoy_or_keepout(p.pos[:2])
                ]
            if not matches:
                matches = [p for p in cur_parts if p.cls_name == goal.part_cls]

            if not matches:
                if self.state_steps < 8:
                    return self._make_hold_chunk(gripper=1.0, steps=4)
                self.goal_idx += 1
                self.retries = 0
                self._set_state("SCAN_PERCEIVE" if self._active_goal() is not None else "HOLD")
                return self._make_hold_chunk(gripper=1.0, steps=4)

            if goal.part_hint_xy is not None:
                target_part = min(
                    matches, key=lambda p: float(np.linalg.norm(p.pos[:2] - goal.part_hint_xy))
                )
            else:
                target_part = max(matches, key=lambda p: p.conf)

            self.active_part = target_part
            if not self._plan_hover_part(target_part, q_meas):
                self.goal_idx += 1
                self.retries = 0
                self._set_state("SCAN_MOVE" if self._active_goal() is not None else "HOLD")
                return self._make_hold_chunk(gripper=1.0, steps=4)

            self._set_state("HOVER_PART")
            assert self.hover_part_q is not None
            return self._make_chunk_toward(self.hover_part_q, gripper=1.0, max_steps=10, speed_scale=0.95)

        # 3. Hover ~12 cm above part -> closed-loop wrist-only look-move-look centering!
        if self.state == "HOVER_PART":
            assert self.hover_part_q is not None
            if self._arrived(self.hover_part_q, q_meas, tol_target=0.008, tol_meas=0.032):
                goal = self._active_goal()
                assert goal is not None and self.active_part is not None
                prev_xy = self.active_part.pos[:2].copy()
                refined = self._wrist_refine_part(images_b64, q_meas, self.active_part)
                self.active_part = refined

                if not self._plan_grasp(goal, refined, q_meas):
                    self.goal_idx += 1
                    self.retries = 0
                    self._set_state("SCAN_MOVE" if self._active_goal() is not None else "HOLD")
                    return self._make_hold_chunk(gripper=1.0, steps=4)

                # If XY shifted > 8 mm (or axial offset moved grasp XY), re-center above grasp first
                assert self.above_grasp_q is not None and self.grasp_q is not None
                shift = float(np.linalg.norm(refined.pos[:2] - prev_xy))
                if shift > 0.008 or abs(self._grasp_axial_off) > 0.005:
                    self._set_state("RECENTER_PART")
                    return self._make_chunk_toward(
                        self.above_grasp_q, gripper=1.0, max_steps=8, speed_scale=0.80
                    )
                self._set_state("DESCEND_GRASP")
                return self._make_chunk_toward(
                    self.grasp_q, gripper=1.0, max_steps=6, speed_scale=0.65
                )
            return self._make_chunk_toward(self.hover_part_q, gripper=1.0, max_steps=10, speed_scale=0.95)

        # 4. Re-center directly above refined grasp XY before straight vertical descent
        if self.state == "RECENTER_PART":
            assert self.above_grasp_q is not None and self.grasp_q is not None
            if self._arrived(self.above_grasp_q, q_meas, tol_target=0.006, tol_meas=0.025):
                self._set_state("DESCEND_GRASP")
                return self._make_chunk_toward(
                    self.grasp_q, gripper=1.0, max_steps=6, speed_scale=0.65
                )
            return self._make_chunk_toward(
                self.above_grasp_q, gripper=1.0, max_steps=8, speed_scale=0.80
            )

        # 5. Descend straight onto grasp pose
        if self.state == "DESCEND_GRASP":
            assert self.grasp_q is not None
            if self._arrived(self.grasp_q, q_meas, tol_target=0.006, tol_meas=0.025):
                self._set_state("CLOSE_GRIPPER")
                return self._make_hold_chunk(gripper=0.0, steps=10)
            return self._make_chunk_toward(
                self.grasp_q, gripper=1.0, max_steps=6, speed_scale=0.65
            )

        # 6. Close gripper + real actuator stall check (gripper_meas > 0.095)
        if self.state == "CLOSE_GRIPPER":
            if self.state_steps >= 16:
                goal = self._active_goal()
                rim_pinch = (
                    goal is not None
                    and PART_SPECS[goal.part_cls]["kind"] == "washer"
                    and gripper_meas < WASHER_RIM_PINCH_THRESH
                )
                if (gripper_meas <= GRIPPER_STALL_THRESH or rim_pinch) and self.retries < MAX_GRASP_RETRIES:
                    # Missed grasp: retry with re-scan and -5 mm lower grasp Z
                    self.retries += 1
                    self._set_state("SCAN_MOVE")
                    assert self.scan_q is not None
                    return self._make_chunk_toward(
                        self.scan_q, gripper=1.0, max_steps=10, speed_scale=0.95
                    )
                self._set_state("LIFT")
                assert self.lift_q is not None
                return self._make_chunk_toward(
                    self.lift_q, gripper=0.0, max_steps=8, speed_scale=0.85
                )
            return self._make_hold_chunk(gripper=0.0, steps=6)

        # 7. Lift clear of table, fixture, and standing bolts -> plan placement
        if self.state == "LIFT":
            assert self.lift_q is not None
            if self._arrived(self.lift_q, q_meas, tol_target=0.010, tol_meas=0.035):
                if gripper_meas <= GRIPPER_STALL_THRESH and self.retries < MAX_GRASP_RETRIES:
                    # Part slipped out during the lift: re-scan and re-grasp
                    self.retries += 1
                    self._set_state("SCAN_MOVE")
                    assert self.scan_q is not None
                    return self._make_chunk_toward(
                        self.scan_q, gripper=1.0, max_steps=10, speed_scale=0.95
                    )
                goal = self._active_goal()
                assert goal is not None
                seat_kind = FIXTURE_SEATS_LOCAL.get(goal.seat_id, {}).get("kind", "")

                # For horizontal bolt bore insertion, optionally do a quick top-down wrist look
                # over the fixture to lock fixture_pose before rotating the bolt horizontal
                if (
                    not self._fixture_wrist_refined
                    and not self._laying_flat_step
                    and seat_kind == "hole_vertical"
                    and PART_SPECS[goal.part_cls]["kind"] == "bolt"
                ):
                    fx_xy = self.fixture_pose.to_world((0.0, 0.0))
                    q_ref, _, pe, _ = self._solve_top_down_min_yaw(
                        np.array([float(fx_xy[0]), float(fx_xy[1]), HIGH_TRANSIT_EE_Z], dtype=np.float64),
                        self._fy_grasp,
                        q_meas,
                        sym_period=math.pi,
                    )
                    if pe < 0.025:
                        self.fixture_refine_q = q_ref
                        self._set_state("FIXTURE_REFINE")
                        return self._make_chunk_toward(
                            q_ref, gripper=0.0, max_steps=10, speed_scale=0.90
                        )

                if not self._plan_place(goal, q_meas):
                    self._set_state("SCAN_MOVE")
                    assert self.scan_q is not None
                    return self._make_chunk_toward(self.scan_q, gripper=1.0, max_steps=10)

                self._set_state("HOVER_SEAT")
                assert self.place_hover_q is not None
                return self._make_chunk_toward(
                    self.place_hover_q, gripper=0.0, max_steps=10, speed_scale=0.85
                )
            return self._make_chunk_toward(self.lift_q, gripper=0.0, max_steps=8, speed_scale=0.85)

        # 7b. Quick top-down wrist-camera look over fixture before horizontal bolt insertion
        if self.state == "FIXTURE_REFINE":
            assert self.fixture_refine_q is not None
            if self._arrived(self.fixture_refine_q, q_meas, tol_target=0.010, tol_meas=0.035):
                self._wrist_refine_fixture_pose(images_b64, q_meas)
                goal = self._active_goal()
                assert goal is not None
                if not self._plan_place(goal, q_meas):
                    self._set_state("SCAN_MOVE")
                    assert self.scan_q is not None
                    return self._make_chunk_toward(self.scan_q, gripper=1.0, max_steps=10)
                self._set_state("HOVER_SEAT")
                assert self.place_hover_q is not None
                return self._make_chunk_toward(
                    self.place_hover_q, gripper=0.0, max_steps=10, speed_scale=0.85
                )
            return self._make_chunk_toward(
                self.fixture_refine_q, gripper=0.0, max_steps=10, speed_scale=0.90
            )

        # 8. Hover above target seat / standing bolt -> wrist-camera look-move-look refinement!
        if self.state == "HOVER_SEAT":
            assert self.place_hover_q is not None
            if self._arrived(self.place_hover_q, q_meas, tol_target=0.008, tol_meas=0.030):
                goal = self._active_goal()
                assert goal is not None
                seat_kind = FIXTURE_SEATS_LOCAL.get(goal.seat_id, {}).get("kind", "")
                part_kind = PART_SPECS[goal.part_cls]["kind"]

                # Closed-loop wrist refinement during top-down precision hovers
                if not goal.seat_id and goal.on_part_cls and self.base_bolt_xy is not None:
                    new_bxy = self._wrist_refine_standing_bolt_xy(
                        images_b64, q_meas, goal.on_part_cls, self.base_bolt_xy
                    )
                    if float(np.linalg.norm(new_bxy - self.base_bolt_xy)) > 0.002:
                        self.base_bolt_xy = new_bxy
                        self._plan_place(goal, q_meas)
                elif seat_kind in ("hex_pocket", "hole_vertical") and part_kind != "bolt":
                    if self._wrist_refine_fixture_pose(images_b64, q_meas):
                        self._plan_place(goal, q_meas)

                if self.place_mid_q is not None:
                    self._set_state("DESCEND_PLACE_MID")
                    return self._make_chunk_toward(
                        self.place_mid_q, gripper=0.0, max_steps=6, speed_scale=0.55
                    )
                self._set_state("DESCEND_PLACE")
                assert self.place_q is not None
                return self._make_chunk_toward(
                    self.place_q, gripper=0.0, max_steps=6, speed_scale=0.50
                )
            return self._make_chunk_toward(
                self.place_hover_q, gripper=0.0, max_steps=10, speed_scale=0.85
            )

        # 9. Intermediate precision guide waypoint (above hex pocket, bore, or standing bolt tip)
        if self.state == "DESCEND_PLACE_MID":
            assert self.place_mid_q is not None and self.place_q is not None
            if self._arrived(self.place_mid_q, q_meas, tol_target=0.006, tol_meas=0.025):
                self._set_state("DESCEND_PLACE")
                return self._make_chunk_toward(
                    self.place_q, gripper=0.0, max_steps=6, speed_scale=0.40
                )
            return self._make_chunk_toward(
                self.place_mid_q, gripper=0.0, max_steps=6, speed_scale=0.55
            )

        # 10. Final seating / insertion descent
        if self.state == "DESCEND_PLACE":
            assert self.place_q is not None
            if self._arrived(self.place_q, q_meas, tol_target=0.006, tol_meas=0.025):
                self._set_state("OPEN_GRIPPER")
                return self._make_hold_chunk(gripper=1.0, steps=10)
            return self._make_chunk_toward(
                self.place_q, gripper=0.0, max_steps=6, speed_scale=0.42
            )

        # 11. Release part cleanly
        if self.state == "OPEN_GRIPPER":
            if self.state_steps >= 10:
                if self.retract_back_q is not None:
                    self._set_state("RETRACT_BACK")
                    return self._make_chunk_toward(
                        self.retract_back_q, gripper=1.0, max_steps=6, speed_scale=0.65
                    )
                self._set_state("RETRACT")
                assert self.retract_q is not None
                return self._make_chunk_toward(
                    self.retract_q, gripper=1.0, max_steps=8, speed_scale=0.85
                )
            return self._make_hold_chunk(gripper=1.0, steps=5)

        # 12. Back out cleanly along -Z_ee (for vertical/standing bolts)
        if self.state == "RETRACT_BACK":
            assert self.retract_back_q is not None and self.retract_q is not None
            if self._arrived(self.retract_back_q, q_meas, tol_target=0.010, tol_meas=0.035):
                self._set_state("RETRACT")
                return self._make_chunk_toward(
                    self.retract_q, gripper=1.0, max_steps=8, speed_scale=0.85
                )
            return self._make_chunk_toward(
                self.retract_back_q, gripper=1.0, max_steps=6, speed_scale=0.65
            )

        # 13. Retract clear & advance to next goal (or re-pick after laying standing bolt flat)
        if self.state == "RETRACT":
            assert self.retract_q is not None
            if self._arrived(self.retract_q, q_meas, tol_target=0.012, tol_meas=0.040):
                if self._laying_flat_step:
                    self._laying_flat_step = False
                    self._set_state("SCAN_MOVE")
                    assert self.scan_q is not None
                    return self._make_chunk_toward(
                        self.scan_q, gripper=1.0, max_steps=10, speed_scale=0.95
                    )
                self.goal_idx += 1
                self.retries = 0
                if self._active_goal() is not None:
                    self._set_state("SCAN_MOVE")
                    assert self.scan_q is not None
                    return self._make_chunk_toward(
                        self.scan_q, gripper=1.0, max_steps=10, speed_scale=0.95
                    )
                self._set_state("HOLD")
                return self._make_hold_chunk(gripper=1.0, steps=12)
            return self._make_chunk_toward(
                self.retract_q, gripper=1.0, max_steps=8, speed_scale=0.85
            )

        # 14. All goals complete: hold safely with open gripper
        return self._make_hold_chunk(gripper=1.0, steps=12)
