# Vendored from tika/realitycheck, branch tikadevin/modal-vla-ik @ f42a5df, experiments/modal_rc/goal_graph.py.
# Code unchanged except import paths: modal_rc.* -> relative (policy.tika_v3.*), and
# rc_engine.embodiment -> .embodiment (rc_engine is not in the judged image; see embodiment.py).
"""Goal graph construction from goal views + natural-language instruction (§1).

Infers an ordered list of manipulation goals (`GoalNode`) plus decoy/keepout
regions from live detections, goal-view detections, fixture pose, and the
episode instruction — without ever branching on hidden task_id strings.
"""
from __future__ import annotations

import re

import math
import sys
import types
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _ensure_vision_ik_importable() -> None:
    """Allow importing geometry/kinematics from vision_ik_policy in engine-only venvs without cv2/rc_sdk."""
    try:
        import cv2  # noqa: F401
    except ModuleNotFoundError:
        sys.modules.setdefault("cv2", types.ModuleType("cv2"))
    try:
        import rc_sdk.policy  # noqa: F401
    except ModuleNotFoundError:
        rc_sdk_mod = sys.modules.setdefault("rc_sdk", types.ModuleType("rc_sdk"))
        pol_mod = types.ModuleType("rc_sdk.policy")

        class _StubPolicy:
            pass

        pol_mod.Policy = _StubPolicy  # type: ignore[attr-defined]
        rc_sdk_mod.policy = pol_mod  # type: ignore[attr-defined]
        sys.modules["rc_sdk.policy"] = pol_mod


_ensure_vision_ik_importable()

from .vision_ik_policy import (  # noqa: E402
    FIXTURE_FOOTPRINT,
    FIXTURE_SEATS_LOCAL,
    PART_SPECS,
    TASK_PART_CLASSES,
    MaskDet,
    Part3D,
)

# ---------------------------------------------------------------------------
# Shared Skill Vocabulary (used by GoalGraph, PrivilegedExpert, record_demos)
# ---------------------------------------------------------------------------

SKILL_TEMPLATES: tuple[str, ...] = (
    "pick <part>",
    "place <part> in tray",
    "stand <bolt> on head in tray",
    "insert <bolt> into <bore>",
    "seat <nut> in <hex>",
    "lay <washer> over <bore>",
    "insert <bolt> through washer into <bore>",
    "drop <washer> onto <bolt>",
    "recover <part>",
)

# Chamfer values (metres) from fixture_v3.json
BORE_CHAMFER_M = 0.008
HEX_CHAMFER_M = 0.004

# Distance threshold below which a part is considered unmoved between live and goal views
STATIC_MOVE_TOL_M = 0.025
# Side-view mask aspect ratio (height / width) indicating a standing bolt
STANDING_MASK_ASPECT_MIN = 1.35


def skill_pick(part_cls: str) -> str:
    return f"pick {part_cls}"


def skill_recover(part_cls: str) -> str:
    return f"recover {part_cls}"


def skill_place(
    part_cls: str,
    seat_id: str,
    pose: str = "",
    on_part_cls: str = "",
) -> str:
    """Format the canonical place/insert/seat/lay/drop/stand skill string."""
    spec = PART_SPECS.get(part_cls, {})
    kind = spec.get("kind", "")

    if not seat_id and on_part_cls:
        return f"drop {part_cls} onto {on_part_cls}"

    if seat_id == "tray":
        if kind == "bolt" and pose == "standing":
            return f"stand {part_cls} on head in tray"
        return f"place {part_cls} in tray"

    seat = FIXTURE_SEATS_LOCAL.get(seat_id, {})
    seat_kind = seat.get("kind", "")

    if seat_kind == "hole_vertical":
        if kind == "washer":
            return f"lay {part_cls} over {seat_id}"
        if on_part_cls:
            return f"insert {part_cls} through washer into {seat_id}"
        return f"insert {part_cls} into {seat_id}"

    if seat_kind == "hex_pocket":
        return f"seat {part_cls} in {seat_id}"

    return f"place {part_cls} in {seat_id or 'tray'}"


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class GoalNode:
    part_cls: str
    seat_id: str
    pose: str = ""
    on_part_cls: str = ""
    part_hint_xy: np.ndarray | None = None
    base_hint_xy: np.ndarray | None = None
    subtask_pick: str = ""
    subtask_place: str = ""

    def __post_init__(self) -> None:
        if not self.subtask_pick:
            self.subtask_pick = skill_pick(self.part_cls)
        if not self.subtask_place:
            self.subtask_place = skill_place(
                self.part_cls, self.seat_id, self.pose, self.on_part_cls
            )


@dataclass
class GoalGraph:
    nodes: list[GoalNode] = field(default_factory=list)
    decoys_xy: list[np.ndarray] = field(default_factory=list)
    keepout_xy: list[np.ndarray] = field(default_factory=list)
    ordered: bool = False

    def __len__(self) -> int:
        return len(self.nodes)

    def __iter__(self):
        return iter(self.nodes)

    def __getitem__(self, idx: int) -> GoalNode:
        return self.nodes[idx]


# ---------------------------------------------------------------------------
# Physical Fit & Geometry Helpers
# ---------------------------------------------------------------------------


def _hex_fit_yaw(part_across_flats: float, pocket_across_flats: float) -> float:
    """Largest yaw error (rad) at which a centred hex nut still clears a hex pocket."""
    corner = part_across_flats / math.sqrt(3.0)
    apothem = 0.5 * pocket_across_flats
    if corner <= 1e-9:
        return 0.0
    ratio = min(1.0, apothem / corner)
    return max(0.0, math.radians(30.0) - math.acos(ratio))


def part_fits_seat(part_cls: str, seat_id: str) -> bool:
    """Exact physical compatibility check matching rc_engine/tasks/tabletop.py:_check_fit."""
    spec = PART_SPECS.get(part_cls)
    seat = FIXTURE_SEATS_LOCAL.get(seat_id)
    if spec is None or seat is None:
        return False

    seat_kind = seat["kind"]
    if seat_kind == "tray":
        return True

    part_kind = spec["kind"]
    if seat_kind == "hole_vertical":
        bore_d = float(seat["diameter"])
        bore_depth = float(seat["depth"])
        if part_kind == "washer":
            return float(spec["od"]) > bore_d + 2.0 * BORE_CHAMFER_M
        if part_kind == "bolt":
            return (
                float(spec["shank_d"]) < bore_d
                and float(spec["head_s"]) > bore_d
                and float(spec["shank_l"]) <= bore_depth
            )
        return False

    if seat_kind == "hex_pocket":
        if part_kind != "nut":
            return False
        return _hex_fit_yaw(float(spec["across_flats"]), float(seat["across_flats"])) > math.radians(2.0)

    return False


def washer_fits_bolt(washer_cls: str, bolt_cls: str) -> bool:
    """Check whether `washer_cls` fits around `bolt_cls` shank and stops under its head."""
    w = PART_SPECS.get(washer_cls)
    b = PART_SPECS.get(bolt_cls)
    if not w or not b or w["kind"] != "washer" or b["kind"] != "bolt":
        return False
    return float(b["shank_d"]) < float(w["id"]) < float(b["head_s"])


def tightest_matching_seat(part_cls: str, seat_kind_filter: str | None = None) -> str | None:
    """Return the tightest compatible fixture seat for `part_cls` (for 'matching size')."""
    spec = PART_SPECS.get(part_cls)
    if spec is None:
        return None
    part_kind = spec["kind"]
    candidates: list[tuple[float, str]] = []
    for sid, sdata in FIXTURE_SEATS_LOCAL.items():
        skind = sdata["kind"]
        if seat_kind_filter is not None and skind != seat_kind_filter:
            continue
        if skind == "tray":
            continue
        if not part_fits_seat(part_cls, sid):
            continue
        if skind == "hole_vertical" and part_kind == "bolt":
            clearance = float(sdata["diameter"]) - float(spec["shank_d"])
            candidates.append((clearance, sid))
        elif skind == "hex_pocket" and part_kind == "nut":
            clearance = float(sdata["across_flats"]) - float(spec["across_flats"])
            candidates.append((clearance, sid))
        elif skind == "hole_vertical" and part_kind == "washer":
            # Prefer largest bore the washer still bridges (e.g., bore_m30 for washer_m33)
            clearance = float(spec["od"]) - (float(sdata["diameter"]) + 2.0 * BORE_CHAMFER_M)
            candidates.append((clearance, sid))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def _is_on_fixture(fixture_pose: Any, world_xy: np.ndarray | tuple[float, float], margin: float = 0.025) -> bool:
    lx, ly = fixture_pose.to_local(world_xy)
    hx = 0.5 * FIXTURE_FOOTPRINT[0] + margin
    hy = 0.5 * FIXTURE_FOOTPRINT[1] + margin
    return abs(float(lx)) <= hx and abs(float(ly)) <= hy


def _match_goal_part_to_seat(
    part_cls: str,
    goal_xy: np.ndarray,
    fixture_pose: Any,
    instr_lower: str,
) -> str | None:
    """Match a goal-view part at `goal_xy` on the fixture to its best compatible seat."""
    lx, ly = fixture_pose.to_local(goal_xy)
    lx_f, ly_f = float(lx), float(ly)

    # Inside tray region (fixture local x < -0.022)
    tray_seat = FIXTURE_SEATS_LOCAL["tray"]
    tx, ty = tray_seat["xy"]
    thx, thy = tray_seat["half"]
    if lx_f < -0.022 and abs(lx_f - tx) <= thx + 0.030 and abs(ly_f - ty) <= thy + 0.030:
        return "tray"

    # Otherwise find closest compatible seat on the raised block
    best_seat: str | None = None
    best_score = 1e9
    prefer_matching = ("matching" in instr_lower) or ("fits" in instr_lower)
    tight_seat = tightest_matching_seat(part_cls) if prefer_matching else None

    for sid, sdata in FIXTURE_SEATS_LOCAL.items():
        if sdata["kind"] == "tray":
            continue
        if not part_fits_seat(part_cls, sid):
            continue
        sx, sy = sdata["xy"]
        dist = math.hypot(lx_f - float(sx), ly_f - float(sy))
        if dist > 0.065:
            continue
        # Slight tie-break bonus for exact size match
        bonus = -0.010 if (tight_seat is not None and sid == tight_seat) else 0.0
        sc = dist + bonus
        if sc < best_score:
            best_score = sc
            best_seat = sid

    if best_seat is not None:
        return best_seat

    # Fallback: if on fixture and compatible with tray
    if _is_on_fixture(fixture_pose, goal_xy, margin=0.03):
        if "tray" in instr_lower:
            return "tray"
        tight = tightest_matching_seat(part_cls)
        if tight is not None:
            return tight
        return "tray"
    return None


def _side_view_mask_is_standing(
    part_cls: str,
    goal_dets: dict[str, list[MaskDet]] | None,
) -> bool:
    """Check side-view ('left', 'right') goal masks for tall/narrow aspect ratio (h/w > 1.35)."""
    if not goal_dets:
        return False
    for cname in ("left", "right"):
        for det in goal_dets.get(cname, ()):
            if det.cls_name != part_cls:
                continue
            ys, xs = np.nonzero(det.mask)
            if len(xs) < 15:
                continue
            w = float(xs.max() - xs.min() + 1)
            h = float(ys.max() - ys.min() + 1)
            if w > 0.0 and (h / w) > STANDING_MASK_ASPECT_MIN:
                return True
    return False


# ---------------------------------------------------------------------------
# Instruction Parser (tie-breaking + fallback)
# ---------------------------------------------------------------------------


def _parse_instruction_hints(instruction: str) -> dict[str, Any]:
    s = instruction.lower()
    return {
        "smaller": any(k in s for k in ("smaller", "shorter", "smallest", "shortest")),
        "larger": any(k in s for k in ("larger", "longer", "bigger", "largest", "longest")),
        "nearer_tray": any(
            k in s
            for k in (
                "nearer the tray",
                "closer to the tray",
                "nearest the tray",
                "nearest to the tray",
            )
        ),
        "matching_size": ("matching" in s) or ("matches its size" in s) or ("its hole" in s) or ("its hex" in s),
        "stand": any(k in s for k in ("stand", "standing", "on its head", "upright")),
        "mentions_washer": "washer" in s,
        "mentions_bolt": "bolt" in s,
        "mentions_nut": "nut" in s,
        "mentions_tray": "tray" in s,
        "mentions_hole": any(k in s for k in ("hole", "bore", "insert")),
        "mentions_pocket": any(k in s for k in ("pocket", "hex")),
        "mentions_through": "through" in s,
        "mentions_onto_bolt": (
            "washer" in s
            and "bolt" in s
            and any(
                k in s
                for k in (
                    "onto", "on the standing", "over the standing", "on the bolt", "over the bolt",
                    "shank", "standing bolt", "upright bolt", "on its head",
                )
            )
            and not any(k in s for k in ("tray", "hole", "bore"))
        ),
    }


def _select_live_part_for_class(
    part_cls: str,
    candidates: list[Part3D],
    hints: dict[str, Any],
    fixture_pose: Any,
) -> Part3D | None:
    """Select the best live Part3D candidate for `part_cls` using instruction tie-breakers."""
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    tray_xy = fixture_pose.to_world(FIXTURE_SEATS_LOCAL["tray"]["xy"])
    if hints["nearer_tray"]:
        return min(candidates, key=lambda p: float(np.linalg.norm(p.pos[:2] - tray_xy)))
    return max(candidates, key=lambda p: p.conf)


def _select_bolt_by_instruction(
    bolts: list[Part3D],
    hints: dict[str, Any],
    fixture_pose: Any,
) -> Part3D | None:
    if not bolts:
        return None
    if len(bolts) == 1:
        return bolts[0]
    if hints["smaller"]:
        return min(bolts, key=lambda p: float(PART_SPECS[p.cls_name].get("length", 0.0)))
    if hints["larger"]:
        return max(bolts, key=lambda p: float(PART_SPECS[p.cls_name].get("length", 0.0)))
    if hints["nearer_tray"]:
        tray_xy = fixture_pose.to_world(FIXTURE_SEATS_LOCAL["tray"]["xy"])
        return min(bolts, key=lambda p: float(np.linalg.norm(p.pos[:2] - tray_xy)))
    return max(bolts, key=lambda p: p.conf)


# ---------------------------------------------------------------------------
# Main Entry Point: build_goal_graph
# ---------------------------------------------------------------------------


def build_goal_graph(
    instruction: str,
    cur_parts: list[Part3D],
    goal_parts: list[Part3D],
    fixture_pose: Any,
    goal_dets: dict[str, list[MaskDet]] | None = None,
) -> GoalGraph:
    """Build an ordered `GoalGraph` from instruction, live parts, goal parts, and optional goal masks.

    Never inspects or branches on task_id.
    """
    instr_lower = instruction.lower()
    hints = _parse_instruction_hints(instruction)

    decoys_xy: list[np.ndarray] = []
    keepout_xy: list[np.ndarray] = []

    # 1. Match live parts to goal parts to identify unmoved (static) parts (< 2.5 cm)
    static_cur_indices: set[int] = set()
    static_goal_indices: set[int] = set()

    # Greedy nearest-neighbor matching per class
    pairs: list[tuple[float, int, int]] = []
    for ci, cp in enumerate(cur_parts):
        for gi, gp in enumerate(goal_parts):
            if cp.cls_name != gp.cls_name:
                continue
            d = float(np.linalg.norm(cp.pos[:2] - gp.pos[:2]))
            if d < STATIC_MOVE_TOL_M:
                pairs.append((d, ci, gi))
    pairs.sort(key=lambda x: x[0])
    for _d, ci, gi in pairs:
        if ci in static_cur_indices or gi in static_goal_indices:
            continue
        static_cur_indices.add(ci)
        static_goal_indices.add(gi)

    # Active (movable) live parts vs static parts
    movable_cur: list[Part3D] = []
    static_cur: list[Part3D] = []
    for ci, cp in enumerate(cur_parts):
        if ci in static_cur_indices:
            static_cur.append(cp)
        else:
            movable_cur.append(cp)

    # Standing static bolts are potential bases for washer-on-bolt goals
    standing_static_bolts: list[Part3D] = [
        p for p in static_cur
        if PART_SPECS.get(p.cls_name, {}).get("kind") == "bolt"
        and (p.standing or (p.pos[2] > -0.155))  # elevated CoM above lying table plane
    ]

    # Collect moved goal parts
    moved_goals: list[Part3D] = [
        gp for gi, gp in enumerate(goal_parts) if gi not in static_goal_indices
    ]

    # Track which static parts are base bolts (keepout) vs plain decoys/clutter
    base_bolt_ids: set[int] = set()
    nodes: list[GoalNode] = []
    used_movable_indices: set[int] = set()

    def _claim_live_hint(part_cls: str) -> np.ndarray | None:
        cands = [
            (i, p)
            for i, p in enumerate(movable_cur)
            if i not in used_movable_indices and p.cls_name == part_cls
        ]
        if not cands:
            return None
        chosen = _select_live_part_for_class(part_cls, [p for _, p in cands], hints, fixture_pose)
        if chosen is None:
            return None
        for i, p in cands:
            if p is chosen:
                used_movable_indices.add(i)
                return p.pos[:2].copy()
        return None

    # 2. Process moved goal parts
    for gp in sorted(moved_goals, key=lambda x: -x.conf):
        cls_name = gp.cls_name
        spec = PART_SPECS.get(cls_name)
        if spec is None:
            continue
        kind = spec["kind"]

        # 2a. Check washer sitting at a standing bolt's off-fixture position
        if kind == "washer" and not _is_on_fixture(fixture_pose, gp.pos[:2], margin=0.0):
            matched_bolt: Part3D | None = None
            best_bd = 0.040
            # Check standing static bolts first, then any static bolt
            bolt_pool = standing_static_bolts or [
                p for p in static_cur if PART_SPECS.get(p.cls_name, {}).get("kind") == "bolt"
            ]
            for bp in bolt_pool:
                if not washer_fits_bolt(cls_name, bp.cls_name):
                    continue
                bd = float(np.linalg.norm(gp.pos[:2] - bp.pos[:2]))
                if bd < best_bd:
                    best_bd = bd
                    matched_bolt = bp
            if matched_bolt is not None:
                base_bolt_ids.add(id(matched_bolt))
                keepout_xy.append(matched_bolt.pos[:2].copy())
                hint_xy = _claim_live_hint(cls_name)
                nodes.append(
                    GoalNode(
                        part_cls=cls_name,
                        seat_id="",
                        pose="",
                        on_part_cls=matched_bolt.cls_name,
                        part_hint_xy=hint_xy,
                        base_hint_xy=matched_bolt.pos[:2].copy(),
                        subtask_pick=skill_pick(cls_name),
                        subtask_place=skill_place(cls_name, "", "", matched_bolt.cls_name),
                    )
                )
                continue

        # 2b. Check parts seated on the fixture
        if not _is_on_fixture(fixture_pose, gp.pos[:2], margin=0.030):
            continue
        # Skip clutter classes unless they actually appear as a movable live part
        if cls_name not in TASK_PART_CLASSES and not any(p.cls_name == cls_name for p in movable_cur):
            continue

        seat_id = _match_goal_part_to_seat(cls_name, gp.pos[:2], fixture_pose, instr_lower)
        if seat_id is None:
            continue

        pose = ""
        if seat_id == "tray" and kind == "bolt":
            if gp.standing or _side_view_mask_is_standing(cls_name, goal_dets) or hints["stand"]:
                pose = "standing"

        hint_xy = _claim_live_hint(cls_name)
        nodes.append(
            GoalNode(
                part_cls=cls_name,
                seat_id=seat_id,
                pose=pose,
                on_part_cls="",
                part_hint_xy=hint_xy,
                base_hint_xy=None,
                subtask_pick=skill_pick(cls_name),
                subtask_place=skill_place(cls_name, seat_id, pose, ""),
            )
        )

    # All non-base static parts are decoys / clutter -> never touch
    for cp in static_cur:
        if id(cp) not in base_bolt_ids:
            decoys_xy.append(cp.pos[:2].copy())

    # 3. Detect washer + bolt stacked at the same vertical bore (e.g., bore_m30)
    ordered = False
    washer_nodes_by_seat: dict[str, GoalNode] = {}
    for n in nodes:
        if (
            PART_SPECS.get(n.part_cls, {}).get("kind") == "washer"
            and n.seat_id in FIXTURE_SEATS_LOCAL
            and FIXTURE_SEATS_LOCAL[n.seat_id]["kind"] == "hole_vertical"
        ):
            washer_nodes_by_seat[n.seat_id] = n

    for n in nodes:
        if (
            PART_SPECS.get(n.part_cls, {}).get("kind") == "bolt"
            and n.seat_id in washer_nodes_by_seat
        ):
            wn = washer_nodes_by_seat[n.seat_id]
            if washer_fits_bolt(wn.part_cls, n.part_cls):
                n.on_part_cls = wn.part_cls
                n.subtask_place = skill_place(n.part_cls, n.seat_id, n.pose, wn.part_cls)
                ordered = True

    # Ensure washer always precedes any bolt stacked on it
    if ordered:
        def _stack_sort_key(node: GoalNode) -> tuple[int, str]:
            is_stacked_bolt = 1 if (node.on_part_cls and node.seat_id) else 0
            is_base_washer = 0 if (
                PART_SPECS.get(node.part_cls, {}).get("kind") == "washer"
                and node.seat_id in washer_nodes_by_seat
            ) else 1
            return (is_stacked_bolt * 2 + is_base_washer, node.part_cls)

        nodes.sort(key=_stack_sort_key)

    # 3b. Instruction names a washer into a hole but goal views missed it: stack it under the bolt
    if (
        hints["mentions_washer"]
        and (hints["mentions_hole"] or hints["mentions_through"])
        and not hints["mentions_onto_bolt"]
        and not any(PART_SPECS.get(n.part_cls, {}).get("kind") == "washer" for n in nodes)
    ):
        bolt_node = next(
            (
                n for n in nodes
                if PART_SPECS.get(n.part_cls, {}).get("kind") == "bolt"
                and FIXTURE_SEATS_LOCAL.get(n.seat_id, {}).get("kind") == "hole_vertical"
            ),
            None,
        )
        washers = [
            p for p in (movable_cur or cur_parts)
            if PART_SPECS.get(p.cls_name, {}).get("kind") == "washer"
            and not _is_on_fixture(fixture_pose, p.pos[:2], margin=0.015)
        ]
        washers = [w for w in washers if bolt_node is None or washer_fits_bolt(w.cls_name, bolt_node.part_cls)]
        if bolt_node is not None and washers:
            w = max(washers, key=lambda p: float(p.conf))
            bolt_node.on_part_cls = w.cls_name
            bolt_node.subtask_place = skill_place(bolt_node.part_cls, bolt_node.seat_id, bolt_node.pose, w.cls_name)
            nodes.insert(
                nodes.index(bolt_node),
                GoalNode(part_cls=w.cls_name, seat_id=bolt_node.seat_id, part_hint_xy=w.pos[:2].copy()),
            )
            ordered = True

    # 3c. Washer over a hole and "insert the bolt through it", but goal views missed the bolt
    wnode = next(
        (
            n for n in nodes
            if PART_SPECS.get(n.part_cls, {}).get("kind") == "washer"
            and FIXTURE_SEATS_LOCAL.get(n.seat_id, {}).get("kind") == "hole_vertical"
        ),
        None,
    )
    if (
        wnode is not None
        and "bolt" in instruction.lower()
        and (hints["mentions_through"] or "insert" in instruction.lower())
        and not any(PART_SPECS.get(n.part_cls, {}).get("kind") == "bolt" for n in nodes)
    ):
        bolts = [
            p for p in (movable_cur or cur_parts)
            if PART_SPECS.get(p.cls_name, {}).get("kind") == "bolt"
            and washer_fits_bolt(wnode.part_cls, p.cls_name)
            and not _is_on_fixture(fixture_pose, p.pos[:2], margin=0.015)
        ]
        if bolts:
            b = max(bolts, key=lambda p: float(p.conf))
            nodes.insert(
                nodes.index(wnode) + 1,
                GoalNode(
                    part_cls=b.cls_name,
                    seat_id=wnode.seat_id,
                    on_part_cls=wnode.part_cls,
                    part_hint_xy=b.pos[:2].copy(),
                ),
            )
            ordered = True

    # 4. Instruction-based fallback if goal views were occluded/empty
    # The instruction is authoritative for washer-onto-bolt: goal-view 3D of an elevated washer is unreliable.
    onto_bolt_missing = hints["mentions_onto_bolt"] and not any(n.on_part_cls and not n.seat_id for n in nodes)
    if onto_bolt_missing:
        nodes = []
    if not nodes:
        off_parts = [
            p for p in (movable_cur or cur_parts)
            if p.cls_name in TASK_PART_CLASSES and not _is_on_fixture(fixture_pose, p.pos[:2], margin=0.015)
        ]
        off_bolts = [p for p in off_parts if PART_SPECS[p.cls_name]["kind"] == "bolt"]
        if onto_bolt_missing:
            off_bolts = [
                p for p in cur_parts
                if PART_SPECS.get(p.cls_name, {}).get("kind") == "bolt"
                and not _is_on_fixture(fixture_pose, p.pos[:2], margin=0.015)
            ]
            off_bolts.sort(key=lambda p: (not p.standing, -float(p.pos[2])))
        off_nuts = [p for p in off_parts if PART_SPECS[p.cls_name]["kind"] == "nut"]
        off_washers = [p for p in off_parts if PART_SPECS[p.cls_name]["kind"] == "washer"]

        if hints["mentions_onto_bolt"] and off_washers and off_bolts:
            w = off_washers[0]
            b = next((x for x in off_bolts if x.standing and washer_fits_bolt(w.cls_name, x.cls_name)), None)
            if b is None:
                b = next((x for x in off_bolts if washer_fits_bolt(w.cls_name, x.cls_name)), off_bolts[0])
            keepout_xy.append(b.pos[:2].copy())
            nodes.append(
                GoalNode(
                    part_cls=w.cls_name,
                    seat_id="",
                    on_part_cls=b.cls_name,
                    part_hint_xy=w.pos[:2].copy(),
                    base_hint_xy=b.pos[:2].copy(),
                )
            )
        else:
            if hints["mentions_washer"] and off_washers:
                w = off_washers[0]
                seat = (
                    (tightest_matching_seat(w.cls_name, "hole_vertical") or "bore_m30")
                    if (hints["mentions_hole"] or hints["mentions_through"])
                    else "tray"
                )
                nodes.append(GoalNode(part_cls=w.cls_name, seat_id=seat, part_hint_xy=w.pos[:2].copy()))

            if hints["mentions_bolt"] and off_bolts:
                b = _select_bolt_by_instruction(off_bolts, hints, fixture_pose)
                if b is not None:
                    # Non-selected bolts are decoys
                    for ob in off_bolts:
                        if ob is not b:
                            decoys_xy.append(ob.pos[:2].copy())
                    if hints["mentions_tray"] and not hints["mentions_hole"]:
                        seat = "tray"
                        pose = "standing" if hints["stand"] else ""
                    else:
                        seat = tightest_matching_seat(b.cls_name, "hole_vertical") or PART_SPECS[b.cls_name]["default_seat"]
                        pose = ""
                    on_w = ""
                    if (
                        nodes
                        and PART_SPECS[nodes[0].part_cls]["kind"] == "washer"
                        and nodes[0].seat_id == seat
                        and washer_fits_bolt(nodes[0].part_cls, b.cls_name)
                    ):
                        on_w = nodes[0].part_cls
                        ordered = True
                    nodes.append(
                        GoalNode(
                            part_cls=b.cls_name,
                            seat_id=seat,
                            pose=pose,
                            on_part_cls=on_w,
                            part_hint_xy=b.pos[:2].copy(),
                        )
                    )

            if hints["mentions_nut"] and off_nuts:
                if not re.search(r"\bnuts\b", instruction.lower()):
                    # "the nut": one nut only; extra nut detections are clutter or misclassified washers
                    off_nuts = [max(off_nuts, key=lambda p: float(p.conf))]
                for n in off_nuts:
                    if hints["mentions_tray"] and not hints["mentions_pocket"]:
                        seat = "tray"
                    else:
                        seat = tightest_matching_seat(n.cls_name, "hex_pocket") or PART_SPECS[n.cls_name]["default_seat"]
                    nodes.append(GoalNode(part_cls=n.cls_name, seat_id=seat, part_hint_xy=n.pos[:2].copy()))

    return GoalGraph(
        nodes=nodes,
        decoys_xy=decoys_xy,
        keepout_xy=keepout_xy,
        ordered=ordered,
    )
