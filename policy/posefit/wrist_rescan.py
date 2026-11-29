"""On-demand oblique wrist re-scan and geometric inventory disambiguation for PoseFitPolicy.

Triggered ONLY when the initial 3-view wrist survey produces an inventory that disagrees
with the task instruction (missing required shape, missing explicit M-size, insufficient
count for comparative/plural clauses, or missing standing/leaning bolt).

Two synergistic layers:
  1. Zero-step family-size silhouette refinement: when a discovered nut/bolt has elevated
     multi-view silhouette cost (> 0.12) or an explicitly requested M-size is missing,
     re-tests all kit sizes in that family against the calibrated wrist silhouettes
     (e.g. catches M30 nut misread as M36 nut with 0 extra robot steps).
  2. On-demand 2-to-3-view oblique wrist re-scan (RC_WRIST_RESCAN=1): moves through up to
     3 safety-verified oblique wrist viewpoints (early-exiting as soon as the inventory
     mismatch resolves) that eliminate the home/fwd_right/fwd_left blind spots and give
     25-42 deg oblique side-profile views of behind-fixture standing bolts and far-right/
     near-base corners. After oblique frames are added, also performs strict multi-view
     3D silhouette recovery on reserve clutter / cross-shape clusters.
"""
from __future__ import annotations

import math
import os
import re
import time
from typing import Any, Sequence

import numpy as np

from policy.posefit.offline_env import (
    H,
    HOME_Q,
    KIT_SPECS,
    PRIMARY_KIT_CLASSES,
    W,
    DiscoveredPart,
    FixtureEstimate,
    SurveyFrame,
    _PART_PIECES_CACHE,
    _approx_part_z,
    _part_family,
    _yaw_grid_for,
    canonical_resting_templates,
    is_floating_lean,
    filled,
    fit_part,
    ray_table,
    Rz,
)
from policy.posefit.task_router import parse_instruction, route_task_detailed

def is_rescan_enabled() -> bool:
    return os.environ.get("RC_WRIST_RESCAN", "1") != "0"


MAX_RESCAN_STEP: int = 300

# Safety-verified oblique wrist re-scan waypoints (all 7 arm bodies >= 2.5 cm inside safety box,
# J3 in [-2.60, -0.50], flange_z >= 0.49 m, flange_speed <= 0.31 m/s via safe_survey_step).
RESCAN_WAYPOINTS: tuple[tuple[str, np.ndarray], ...] = (
    # 1. Low-Z oblique left-of-fixture view (cam_pos=[0.65, +0.20, 0.47]): 25-36 deg oblique,
    #    0.48-0.53 m close-up of behind-fixture & far-center/left zone (x=0.72..0.92, y=-0.15..+0.25).
    ("rescan_oblique_left", HOME_Q + np.array([0.45, -0.25, -0.35, 0.90, -0.35, 0.0])),
    # 2. Oblique right-edge / far-right view (cam_pos=[0.62, -0.34, 0.68]): eliminates the
    #    (0.70, -0.50) 0-view blind spot & gives 31 deg oblique view of behind-fixture zone.
    ("rescan_oblique_right", HOME_Q + np.array([-0.36, -0.10, -0.22, 0.95, -0.32, 0.0])),
    # 3. Low-Z oblique near-base view (cam_pos=[0.64, -0.17, 0.48]): 32-43 deg oblique,
    #    0.55 m close-up of close-in r < 0.45 m zone & near corners.
    ("rescan_oblique_near", HOME_Q + np.array([-0.15, -0.18, -0.12, 0.15, -0.15, 0.0])),
)

_SIZE_MM_RE = re.compile(r"m(\d{2})", re.I)
_COMP_SMALL_RE = re.compile(r"\b(?:smaller|smallest|shorter|shortest|thinner|thinnest|littlest)\b", re.I)
_COMP_LARGE_RE = re.compile(r"\b(?:larger|largest|bigger|biggest|longer|longest|thicker|thickest|widest)\b", re.I)
_RING_STAND_RE = re.compile(
    r"\b(?:standing|upright|vertical(?:ly)?|on\s+its\s+head|head[\s-]down)\b",
    re.I,
)
_LEANING_BOLT_RE = re.compile(
    r"\bleaning\b[^.;?!]{0,30}\bbolt\b|\bbolt\b[^.;?!]{0,20}\bleaning\b",
    re.I,
)
_TRAY_WORD_RE = re.compile(r"\b(?:tray|bin|dish)\b", re.I)
_FIXTURE_SEAT_WORD_RE = re.compile(r"\b(?:hole|bore|pocket)s?\b", re.I)
_WASHER_WORD_RE = re.compile(r"\b(?:washer|ring|spacer|shim)s?\b", re.I)
_BOLT_WORD_RE = re.compile(r"\b(?:bolt|screw)s?\b", re.I)
_NUT_WORD_RE = re.compile(r"\bnuts?\b", re.I)


def _part_size_mm(part_class: str) -> int | None:
    m = _SIZE_MM_RE.search(part_class)
    return int(m.group(1)) if m else None


def _is_standing_bolt(dp: DiscoveredPart) -> bool:
    if KIT_SPECS[dp.part_class].shape != "bolt":
        return False
    return dp.state == "standing" or abs(float(dp.rot[2, 0])) > 0.85


def _is_leaning_bolt(dp: DiscoveredPart) -> bool:
    if KIT_SPECS[dp.part_class].shape != "bolt":
        return False
    ax_z = abs(float(dp.rot[2, 0]))
    return dp.state == "leaning" or (0.30 <= ax_z <= 0.90)


def _wants_standing_bolt(instruction: str, clauses: Sequence[dict[str, Any]]) -> bool:
    """True when the instruction describes putting a washer onto an already-standing bolt (ring)."""
    # Ring tasks never involve a fixture hole, bore, pocket, or tray
    if _FIXTURE_SEAT_WORD_RE.search(instruction) or _TRAY_WORD_RE.search(instruction):
        return False
    for c in clauses:
        if c.get("shape") == "washer" and c.get("on") == "bolt" and c.get("seat_kind") is None:
            return True
    if _WASHER_WORD_RE.search(instruction) and _BOLT_WORD_RE.search(instruction):
        if _RING_STAND_RE.search(instruction):
            return True
    return False


def _requested_sizes_by_shape(instruction: str, clauses: Sequence[dict[str, Any]]) -> dict[str, set[int]]:
    req: dict[str, set[int]] = {"bolt": set(), "nut": set(), "washer": set()}
    for c in clauses:
        sh = c.get("shape")
        if sh in req and c.get("size_mm") is not None:
            req[sh].add(int(c["size_mm"]))
        if c.get("seat_mm") is not None:
            sk = c.get("seat_kind")
            if sk == "hole" and sh == "bolt":
                req["bolt"].add(int(c["seat_mm"]))
            elif sk == "pocket" and sh == "nut":
                req["nut"].add(int(c["seat_mm"]))
    # Also catch explicit M-size on the standing bolt in ring instructions (e.g. "standing M24x70 bolt")
    if _wants_standing_bolt(instruction, clauses):
        m = re.search(r"\bm(16|24|30)(?:x\d+)?\s+(?:standing\s+|upright\s+)?bolt\b", instruction, re.I)
        if not m:
            m = re.search(r"\bbolt\s+m(16|24|30)(?:x\d+)?\b", instruction, re.I)
        if m:
            req["bolt"].add(int(m.group(1)))
    return req


def inventory_mismatches(
    instruction: str,
    discovered: Sequence[DiscoveredPart],
    fixture_seats: dict[str, Any] | None = None,
) -> list[str]:
    """Return a list of unambiguous instruction-vs-inventory mismatches (empty = healthy)."""
    if not instruction or not instruction.strip():
        return []

    clauses = parse_instruction(instruction)
    by_shape: dict[str, list[DiscoveredPart]] = {"bolt": [], "nut": [], "washer": []}
    for dp in discovered:
        spec = KIT_SPECS.get(dp.part_class)
        if spec is not None and spec.shape in by_shape:
            by_shape[spec.shape].append(dp)

    reasons: list[str] = []

    for c in clauses:
        sh = c.get("shape")
        if sh not in by_shape:
            continue
        same = by_shape[sh]
        if not same:
            reasons.append(f"missing_shape:{sh}")
        sz = c.get("size_mm")
        if sz is not None and not any(_part_size_mm(d.part_class) == int(sz) for d in same):
            reasons.append(f"missing_size:{sh}_m{int(sz)}")
        smm = c.get("seat_mm")
        sk = c.get("seat_kind")
        if smm is not None and sk in ("hole", "pocket"):
            req_sh = "bolt" if sk == "hole" else "nut"
            if sh == req_sh and not any(_part_size_mm(d.part_class) == int(smm) for d in by_shape[req_sh]):
                reasons.append(f"missing_size:{req_sh}_m{int(smm)}")
        srel = c.get("size_rel")
        if sh in ("bolt", "nut") and srel in ("small", "large") and len(same) < 2:
            # Only trigger comparative missing-part check on true comparative/superlative wording
            # (not plain adjectives like "short bolt" when the sole bolt is already M16).
            is_comp = bool(_COMP_SMALL_RE.search(instruction)) if srel == "small" else bool(_COMP_LARGE_RE.search(instruction))
            already_extreme = (
                len(same) == 1
                and (
                    (srel == "small" and _part_size_mm(same[0].part_class) == (16 if sh == "bolt" else 24))
                    or (srel == "large" and _part_size_mm(same[0].part_class) == (30 if sh == "bolt" else 36))
                )
            )
            if is_comp and not already_extreme:
                reasons.append(f"comparative_{srel}:{sh}")
        elif sh in ("bolt", "nut") and srel == "middle" and len(same) < 3 and c.get("seat_mm") is None:
            reasons.append(f"comparative_middle:{sh}")
        if c.get("plural") and len(same) < 2:
            reasons.append(f"plural:{sh}")
        on_sh = c.get("on")
        if on_sh in by_shape and not by_shape[on_sh]:
            reasons.append(f"missing_on:{on_sh}")

    # Ring task: requires a standing bolt on the table
    if _wants_standing_bolt(instruction, clauses):
        if not by_shape["washer"]:
            reasons.append("missing_shape:washer")
        if not any(_is_standing_bolt(d) for d in by_shape["bolt"]):
            reasons.append("missing_standing_bolt")
        req_sizes = _requested_sizes_by_shape(instruction, clauses)["bolt"]
        for rmm in req_sizes:
            if not any(_is_standing_bolt(d) and _part_size_mm(d.part_class) == rmm for d in by_shape["bolt"]):
                reasons.append(f"missing_standing_bolt:m{rmm}")

    # Explicit leaning bolt descriptor
    if _LEANING_BOLT_RE.search(instruction) and not any(_is_leaning_bolt(d) for d in by_shape["bolt"]):
        reasons.append("missing_leaning_bolt")

    # Non-empty parsed clauses that fail to produce any routed goal
    if clauses and fixture_seats is not None:
        det_dicts = [
            {
                "id": d.name,
                "part_type": d.part_class,
                "shape": KIT_SPECS[d.part_class].shape,
                "pos": d.pos,
                "diameter_m": KIT_SPECS[d.part_class].diameter,
                "length_m": KIT_SPECS[d.part_class].length,
                "across_flats_m": KIT_SPECS[d.part_class].across_flats,
                "outer_diameter_m": KIT_SPECS[d.part_class].outer_diameter,
                "pose": d.state,
            }
            for d in discovered
            if d.part_class in KIT_SPECS
        ]
        if not route_task_detailed(instruction, None, det_dicts, fixture_seats):
            reasons.append("empty_routed_goals")

    return list(dict.fromkeys(reasons))


def _build_clusters(
    frames: Sequence[SurveyFrame],
    perc_results: Sequence[Any],
    fixture_est: FixtureEstimate,
    min_px: int = 25,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """Mirror offline_env.discover_and_fit_parts clustering to retrieve masks/cares/cams."""
    frame_dets: list[list[dict[str, Any]]] = []
    frame_occluders: list[np.ndarray] = []

    for i, (fr, res) in enumerate(zip(frames, perc_results)):
        fmk = fixture_est.masks[i] if i < len(fixture_est.masks) else res.fixture_mask
        all_parts_mask = np.zeros((H, W), dtype=bool)
        dets_i: list[dict[str, Any]] = []
        for det in res.parts:
            all_parts_mask |= det.mask
            clean = det.mask & ~fr.gripper_mask
            area = int(clean.sum())
            if area < min_px:
                continue
            if fmk.any() and float((clean & fmk).sum()) / area > 0.90:
                continue
            ys, xs = np.nonzero(clean)
            z_est = _approx_part_z(det.part_class, det.resting_state)
            xy_ray = ray_table([float(xs.mean()), float(ys.mean())], fr.cam, z_est)
            if not (0.20 <= xy_ray[0] <= 1.25 and -0.65 <= xy_ray[1] <= 0.65):
                continue
            dets_i.append({
                "frame_idx": i,
                "det": det,
                "mask": det.mask,
                "area": area,
                "xy_ray": xy_ray,
                "family": _part_family(det.part_class),
            })
        frame_dets.append(dets_i)
        frame_occluders.append(fr.gripper_mask | fmk | all_parts_mask)

    all_items = [item for sub in frame_dets for item in sub]
    all_items.sort(key=lambda d: (d["family"] != "clutter", float(d["det"].conf) * math.sqrt(d["area"])), reverse=True)

    clusters: list[dict[str, Any]] = []
    for item in all_items:
        best_c = None
        best_dist = 1e9
        for cl in clusters:
            if item["frame_idx"] in cl["by_frame"]:
                continue
            dist = float(np.linalg.norm(item["xy_ray"] - cl["xy_mean"]))
            same_fam = item["family"] == cl["family"]
            thresh = 0.065 if same_fam else 0.030
            if dist < thresh and dist < best_dist:
                best_dist = dist
                best_c = cl
        if best_c is not None:
            best_c["by_frame"][item["frame_idx"]] = item
            pts = [it["xy_ray"] for it in best_c["by_frame"].values()]
            best_c["xy_mean"] = np.mean(pts, axis=0)
        else:
            clusters.append({
                "family": item["family"],
                "xy_mean": item["xy_ray"].copy(),
                "by_frame": {item["frame_idx"]: item},
            })

    return clusters, frame_occluders


def _cluster_views(
    cl: dict[str, Any],
    frames: Sequence[SurveyFrame],
    frame_occluders: Sequence[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray], list[Any], list[str], float, int]:
    obs, cares, cams, used = [], [], [], []
    max_conf = 0.0
    max_area = 0
    for fidx, it in sorted(cl["by_frame"].items()):
        mk = it["mask"]
        care = ~(frame_occluders[fidx] & ~mk)
        obs.append(filled(mk))
        cares.append(care)
        cams.append(frames[fidx].cam)
        used.append(frames[fidx].name)
        max_conf = max(max_conf, float(it["det"].conf))
        max_area = max(max_area, int(it["area"]))
    return obs, cares, cams, used, max_conf, max_area


def _fit_candidates(
    obs_l: Sequence[np.ndarray],
    cares_l: Sequence[np.ndarray],
    cams_l: Sequence[Any],
    fixture_est: FixtureEstimate,
    classes_to_try: Sequence[str],
    states_to_try: Sequence[str],
    fast: bool = False,
):
    best_local = None
    for pcls in classes_to_try:
        spec = KIT_SPECS[pcls]
        pieces = _PART_PIECES_CACHE[pcls]
        templates = canonical_resting_templates(spec, pieces, fixture_est.pose, states=states_to_try)
        for st_name, z0, R0 in templates:
            if spec.shape == "bolt" and st_name == "standing":
                # Standing bolt hex head has 6-fold rotational symmetry -> 2x faster & 3x finer!
                ya, yp = 6, math.pi / 3.0
            else:
                ya, yp = _yaw_grid_for(spec.shape, st_name)
                if fast and ya > 6:
                    ya = 6
            x, y, yaw, cst, _ = fit_part(obs_l, cares_l, cams_l, pieces, z0, R0, yaw_angles=ya, yaw_period=yp)
            if st_name == "leaning" and is_floating_lean(x, y, fixture_est.pose):
                continue
            if best_local is None or cst < best_local[0]:
                best_local = (float(cst), pcls, st_name, np.array([x, y, z0], dtype=float), Rz(yaw) @ R0)
    return best_local


def _cluster_top_vote(cl: dict[str, Any]) -> tuple[str, str, list[str]]:
    cls_votes: dict[str, float] = {}
    state_votes: dict[str, float] = {}
    for it in cl["by_frame"].values():
        w = float(it["det"].conf) * math.sqrt(float(it["area"]))
        c_name = it["det"].part_class
        s_name = it["det"].resting_state
        cls_votes[c_name] = cls_votes.get(c_name, 0.0) + w
        state_votes[s_name] = state_votes.get(s_name, 0.0) + w
    top_cls = max(cls_votes, key=cls_votes.get)
    top_state = max(state_votes, key=state_votes.get)
    seen_kit = [c for c in sorted(cls_votes, key=cls_votes.get, reverse=True) if c in KIT_SPECS and c != "clutter"]
    return top_cls, top_state, list(dict.fromkeys(seen_kit))


def incremental_rescan_discover(
    frames: Sequence[SurveyFrame],
    perc_results: Sequence[Any],
    fixture_est: FixtureEstimate,
    prev_discovered: Sequence[DiscoveredPart],
    instruction: str,
    budget_sec: float = 1.8,
) -> list[DiscoveredPart]:
    """Fast incremental discovery after a rescan frame: keeps clean prior parts (cost <= 0.12)
    without re-fitting them, and fits ONLY new/changed clusters + targeted clutter recovery
    within `budget_sec` so single /act calls stay fast (< 1.5 s)."""
    t0 = time.perf_counter()
    parts = list(prev_discovered)
    clusters, frame_occluders = _build_clusters(frames, perc_results, fixture_est)
    if not clusters:
        return parts

    # Match existing parts to clusters by XY
    used_cluster_idxs: set[int] = set()
    part_to_cl: dict[int, int] = {}
    for i, dp in enumerate(parts):
        best_ci = None
        best_d = 0.065
        for ci, cl in enumerate(clusters):
            if ci in used_cluster_idxs:
                continue
            d = float(np.linalg.norm(cl["xy_mean"] - dp.pos[:2]))
            if d < best_d:
                best_d = d
                best_ci = ci
        if best_ci is not None:
            used_cluster_idxs.add(best_ci)
            part_to_cl[i] = best_ci

    changed = False
    new_frame_idx = len(frames) - 1

    # 1. Check if any existing part's cluster got a DIFFERENT family vote in the new oblique frame
    #    (e.g. nut_m24 in 3-view -> bolt__standing in oblique view!)
    for i, dp in enumerate(parts):
        if time.perf_counter() - t0 > budget_sec:
            break
        ci = part_to_cl.get(i)
        if ci is None:
            continue
        cl = clusters[ci]
        if new_frame_idx not in cl["by_frame"]:
            continue
        new_det = cl["by_frame"][new_frame_idx]["det"]
        old_fam = _part_family(dp.part_class)
        new_fam = _part_family(new_det.part_class)
        if new_fam != "clutter" and (new_fam != old_fam or (new_fam == "bolt" and new_det.resting_state != dp.state)):
            obs, cares, cams, used, mconf, _ = _cluster_views(cl, frames, frame_occluders)
            if not obs:
                continue
            cand_cls = list(PRIMARY_KIT_CLASSES[new_fam]) if new_fam in PRIMARY_KIT_CLASSES else [new_det.part_class]
            if new_fam == "bolt":
                states = ("standing",) if new_det.resting_state == "standing" else ("lying", "standing")
            elif new_fam == "nut":
                states = ("flat", "on_edge")
            else:
                states = ("flat",)
            fit = _fit_candidates(obs, cares, cams, fixture_est, cand_cls, states, fast=False)
            if fit is not None and fit[0] < 0.25:
                cst, fit_cls, fit_st, est_pos, est_rot = fit
                parts[i] = DiscoveredPart(
                    name=dp.name,
                    part_class=fit_cls,
                    state=fit_st,
                    pos=est_pos,
                    rot=est_rot,
                    cost=cst,
                    views_used=used,
                    conf=mconf,
                )
                changed = True

    # 2. Fit any NEWLY discovered kit cluster not matched to an existing part
    for ci, cl in enumerate(clusters):
        if ci in used_cluster_idxs:
            continue
        if time.perf_counter() - t0 > budget_sec:
            break
        top_cls, top_state, seen_kit = _cluster_top_vote(cl)
        if top_cls == "clutter" or top_cls not in KIT_SPECS or not seen_kit:
            continue
        obs, cares, cams, used, mconf, _ = _cluster_views(cl, frames, frame_occluders)
        if not obs:
            continue
        fam = _part_family(top_cls)
        if fam == "bolt":
            states = ("standing",) if top_state == "standing" else (("leaning", "standing", "lying") if top_state == "leaning" else ("lying",))
        elif fam == "nut":
            states = ("flat",) if top_state == "flat" else ("on_edge", "flat")
        else:
            states = ("flat",)
        # Also test all sizes in family if top_state == standing (YOLO often swaps M24/M30 standing)
        cands = list(PRIMARY_KIT_CLASSES[fam]) if (fam == "bolt" and top_state == "standing") else seen_kit
        fit = _fit_candidates(obs, cares, cams, fixture_est, cands, states, fast=False)
        if fit is not None and fit[0] < 0.35:
            cst, fit_cls, fit_st, est_pos, est_rot = fit
            parts.append(
                DiscoveredPart(
                    name=f"{fit_cls}_new",
                    part_class=fit_cls,
                    state=fit_st,
                    pos=est_pos,
                    rot=est_rot,
                    cost=cst,
                    views_used=used,
                    conf=mconf,
                )
            )
            used_cluster_idxs.add(ci)
            changed = True

    if changed:
        parts = _renumber_discovered(parts)

    # 3. If mismatches remain and time budget allows, run targeted size/clutter recovery
    rem = budget_sec - (time.perf_counter() - t0)
    if rem > 0.15:
        parts = refine_discovered_parts(
            frames,
            perc_results,
            fixture_est,
            parts,
            instruction=instruction,
            allow_clutter_recovery=True,
            budget_sec=rem,
        )
    return parts


def _renumber_discovered(parts: list[DiscoveredPart]) -> list[DiscoveredPart]:
    counts: dict[str, int] = {}
    out: list[DiscoveredPart] = []
    for dp in parts:
        idx = counts.get(dp.part_class, 0)
        counts[dp.part_class] = idx + 1
        out.append(
            DiscoveredPart(
                name=f"{dp.part_class}_{idx}",
                part_class=dp.part_class,
                state=dp.state,
                pos=dp.pos,
                rot=dp.rot,
                cost=dp.cost,
                views_used=dp.views_used,
                conf=dp.conf,
            )
        )
    return out


def refine_discovered_parts(
    frames: Sequence[SurveyFrame],
    perc_results: Sequence[Any],
    fixture_est: FixtureEstimate,
    discovered: Sequence[DiscoveredPart],
    instruction: str,
    allow_clutter_recovery: bool = False,
    budget_sec: float = 0.9,
) -> list[DiscoveredPart]:
    """Geometric disambiguation & targeted missing-part recovery on accumulated survey frames.

    Fast path: if every discovered part already has cost <= 0.12 and inventory_mismatches is
    empty, returns `list(discovered)` immediately with zero extra 3D fits (0.000 s).
    """
    t0 = time.perf_counter()
    parts = list(discovered)
    clauses = parse_instruction(instruction)
    req_sizes = _requested_sizes_by_shape(instruction, clauses)
    mismatches = inventory_mismatches(instruction, parts, fixture_est.seats)

    # Check whether any discovered bolt/nut needs same-family size verification
    needs_size_check = []
    for i, dp in enumerate(parts):
        fam = _part_family(dp.part_class)
        if fam not in ("bolt", "nut"):
            continue
        missing_req_in_fam = any(
            not any(_part_size_mm(p.part_class) == rmm for p in parts if _part_family(p.part_class) == fam)
            for rmm in req_sizes[fam]
        )
        if dp.cost > 0.12 or missing_req_in_fam:
            needs_size_check.append((i, fam, missing_req_in_fam))

    if not needs_size_check and not (allow_clutter_recovery and mismatches):
        return parts

    clusters, frame_occluders = _build_clusters(frames, perc_results, fixture_est)
    if not clusters:
        return parts

    # Match each discovered part to its closest cluster by XY
    used_cluster_idxs: set[int] = set()
    part_to_cl: dict[int, int] = {}
    for i, dp in enumerate(parts):
        best_ci = None
        best_d = 0.06
        for ci, cl in enumerate(clusters):
            if ci in used_cluster_idxs:
                continue
            d = float(np.linalg.norm(cl["xy_mean"] - dp.pos[:2]))
            if d < best_d:
                best_d = d
                best_ci = ci
        if best_ci is not None:
            used_cluster_idxs.add(best_ci)
            part_to_cl[i] = best_ci

    changed = False

    # 1. Zero-step same-family size verification (e.g. M30 nut misread as M36 nut at cost=0.23)
    for i, fam, missing_req_in_fam in needs_size_check:
        if time.perf_counter() - t0 > budget_sec:
            break
        ci = part_to_cl.get(i)
        if ci is None:
            continue
        dp = parts[i]
        other_sizes = [c for c in PRIMARY_KIT_CLASSES[fam] if c != dp.part_class]
        if not other_sizes:
            continue
        obs, cares, cams, used, mconf, _ = _cluster_views(clusters[ci], frames, frame_occluders)
        if not obs:
            continue
        states = (dp.state,) if fam == "bolt" else ("flat", "on_edge")
        alt = _fit_candidates(obs, cares, cams, fixture_est, other_sizes, states, fast=True)
        if alt is None:
            continue
        alt_cst, alt_cls, alt_st, alt_pos, alt_rot = alt
        alt_mm = _part_size_mm(alt_cls)
        matches_req = alt_mm is not None and alt_mm in req_sizes[fam]
        margin = 0.015 if (missing_req_in_fam and matches_req and alt_cst < 0.25) else 0.035
        if alt_cst < dp.cost - margin:
            parts[i] = DiscoveredPart(
                name=dp.name,
                part_class=alt_cls,
                state=alt_st,
                pos=alt_pos,
                rot=alt_rot,
                cost=alt_cst,
                views_used=used,
                conf=mconf,
            )
            changed = True

    # 2. Targeted clutter & cross-shape recovery (only when oblique rescan views are present)
    mismatches = inventory_mismatches(instruction, parts, fixture_est.seats)
    if allow_clutter_recovery and mismatches and (time.perf_counter() - t0 < budget_sec):
        unmatched_cis = [ci for ci in range(len(clusters)) if ci not in used_cluster_idxs]

        # 2a. Missing standing bolt (ring task) -> check clutter clusters AND nut clusters if no nut mentioned
        if any(m.startswith("missing_standing_bolt") for m in mismatches):
            cand_bolts = [
                c for c in PRIMARY_KIT_CLASSES["bolt"]
                if (not req_sizes["bolt"]) or (_part_size_mm(c) in req_sizes["bolt"])
            ] or list(PRIMARY_KIT_CLASSES["bolt"])
            best_hit = None
            for ci in unmatched_cis:
                if time.perf_counter() - t0 > budget_sec:
                    break
                obs, cares, cams, used, mconf, max_area = _cluster_views(clusters[ci], frames, frame_occluders)
                if max_area < 120:
                    continue
                fit = _fit_candidates(obs, cares, cams, fixture_est, cand_bolts, ("standing",), fast=True)
                if fit is not None and fit[0] < 0.22:
                    if best_hit is None or fit[0] < best_hit[0]:
                        best_hit = (fit[0], "clutter", ci, fit, used, mconf)
            # Also check nut-labeled clusters when instruction never mentions a nut
            if best_hit is None and not _NUT_WORD_RE.search(instruction):
                for pi, dp in enumerate(parts):
                    if time.perf_counter() - t0 > budget_sec:
                        break
                    if _part_family(dp.part_class) != "nut" or pi not in part_to_cl:
                        continue
                    ci = part_to_cl[pi]
                    obs, cares, cams, used, mconf, _ = _cluster_views(clusters[ci], frames, frame_occluders)
                    if not obs:
                        continue
                    fit = _fit_candidates(obs, cares, cams, fixture_est, cand_bolts, ("standing",), fast=True)
                    if fit is not None and fit[0] < 0.20 and fit[0] <= dp.cost + 0.04:
                        if best_hit is None or fit[0] < best_hit[0]:
                            best_hit = (fit[0], "replace", pi, fit, used, mconf)
            if best_hit is not None:
                _, mode, idx_ref, (cst, fit_cls, fit_st, est_pos, est_rot), used, mconf = best_hit
                new_dp = DiscoveredPart(
                    name=f"{fit_cls}_rec",
                    part_class=fit_cls,
                    state=fit_st,
                    pos=est_pos,
                    rot=est_rot,
                    cost=cst,
                    views_used=used,
                    conf=mconf,
                )
                if mode == "clutter":
                    parts.append(new_dp)
                    used_cluster_idxs.add(idx_ref)
                    unmatched_cis = [ci for ci in unmatched_cis if ci != idx_ref]
                else:
                    parts[idx_ref] = new_dp
                changed = True

        # 2b. Missing bolt/nut/washer from comparative, explicit size, or missing shape
        mismatches = inventory_mismatches(instruction, parts, fixture_est.seats)
        for sh in ("bolt", "nut", "washer"):
            if time.perf_counter() - t0 > budget_sec:
                break
            sh_missing = any(
                m.endswith(f":{sh}") or f":{sh}_m" in m or (sh == "bolt" and m == "missing_leaning_bolt")
                for m in mismatches
            )
            if not sh_missing or not unmatched_cis:
                continue
            cand_cls = [
                c for c in PRIMARY_KIT_CLASSES[sh]
                if (not req_sizes[sh])
                or (_part_size_mm(c) in req_sizes[sh])
                or any(m.startswith("comparative_") or m.startswith("plural:") for m in mismatches)
            ] or list(PRIMARY_KIT_CLASSES[sh])
            if sh == "bolt":
                states = ("leaning",) if "missing_leaning_bolt" in mismatches else ("standing", "lying")
                cost_lim = 0.22
            elif sh == "nut":
                states = ("flat", "on_edge")
                cost_lim = 0.24
            else:
                states = ("flat",)
                cost_lim = 0.24

            best_cl = None
            for ci in unmatched_cis:
                if time.perf_counter() - t0 > budget_sec:
                    break
                obs, cares, cams, used, mconf, max_area = _cluster_views(clusters[ci], frames, frame_occluders)
                if max_area < 120:
                    continue
                fit = _fit_candidates(obs, cares, cams, fixture_est, cand_cls, states, fast=True)
                if fit is not None and fit[0] < cost_lim:
                    if best_cl is None or fit[0] < best_cl[0]:
                        best_cl = (fit[0], ci, fit, used, mconf)
            if best_cl is not None:
                _, ci, (cst, fit_cls, fit_st, est_pos, est_rot), used, mconf = best_cl
                parts.append(
                    DiscoveredPart(
                        name=f"{fit_cls}_rec",
                        part_class=fit_cls,
                        state=fit_st,
                        pos=est_pos,
                        rot=est_rot,
                        cost=cst,
                        views_used=used,
                        conf=mconf,
                    )
                )
                used_cluster_idxs.add(ci)
                unmatched_cis = [x for x in unmatched_cis if x != ci]
                changed = True

    return _renumber_discovered(parts) if changed else parts
