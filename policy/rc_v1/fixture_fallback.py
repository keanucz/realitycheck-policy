"""Fixture fallback for the look phase (from natalie/check-retry-0157 eaec1a5, check_retry.fixture_fallback): when the
look finds no fixture (the box under the detector's 0.25 or fewer than 3 keypoints at 0.5), try weaker keypoints and a
low-confidence box, refine each pose on the exact wrist view, and keep it only when the block's cyan silhouette
confirms it (IoU >= 0.85). Eval seed 0: every task stopped at step 61 without it. RC_FIXTURE_FALLBACK=0 turns it off."""
from __future__ import annotations

import os

import numpy as np

NEVER_DECLINE = True
FIXTURE_FALLBACK = os.environ.get("RC_FIXTURE_FALLBACK", "1") == "1"
FALLBACK_CONFS = (0.3, 0.15)   # keypoint confidences tried when none reaches the look's 0.5
FALLBACK_IOU = 0.85            # the wrist-view silhouette must confirm the pose this well (the refiner's own bar)
FALLBACK_BOX_CONF = 0.05       # the fixture box confidence the second try accepts (the look's detector: 0.25)


def _wrist_iou(refiner, rgb, cam, pose) -> float:
    from .fixture_refine import _observe, _project
    projected = _project(refiner.boxes, cam, pose)
    mask = _observe(rgb, projected)
    return 0.0 if mask is None else float(mask.iou(projected))


def fixture_fallback(pol, st, views, nominal, kps):
    """C2: the look found no fixture (fewer than 3 keypoints at 0.5): the keypoints at lower confidence (also from a
    fixture box found at FALLBACK_BOX_CONF, under the detector's 0.25), each pose refined on the exact wrist view and
    kept only when the block's cyan silhouette confirms it (IoU >= 0.85, the refiner's own bar)."""
    if not (NEVER_DECLINE and FIXTURE_FALLBACK) or getattr(pol, "fixture_refiner", None) is None:
        return None   # every rc_v1-based policy (stack's lean_stack too): without a fixture the episode scores 0
    rgb, cam = views.get("wrist"), nominal.get("wrist")
    if rgb is None or cam is None:
        return None
    best, seen = None, {}
    sets = [("box 0.25", kps)]
    try:
        sets.append((f"box {FALLBACK_BOX_CONF}", {c: pol.perc.detect_seats(img, conf=FALLBACK_BOX_CONF)
                                                 for c, img in views.items()}))
    except Exception as exc:
        st.notes.append(f"fixture fallback: low-confidence seat detection failed ({type(exc).__name__}: {exc})")
    for label, kp_set in sets:
        seen[label] = {c: (0 if k is None else int((k[:, 2] >= FALLBACK_CONFS[-1]).sum())) for c, k in kp_set.items()}
        for conf in FALLBACK_CONFS:
            try:
                pose = pol.perc.fixture_pose(views, nominal, min_conf=conf, keypoints=kp_set)
                if pose is None:
                    continue
                fitted = pol.fixture_refiner.fit_pose(rgb, cam, pose)
                iou = _wrist_iou(pol.fixture_refiner, rgb, cam, fitted)
            except Exception as exc:   # a fallback only
                st.notes.append(f"fixture fallback ({label}, keypoint conf {conf}) failed ({type(exc).__name__}: {exc})")
                continue
            st.notes.append(f"fixture fallback ({label}, keypoint conf {conf}): pose ({pose[0]:.3f}, {pose[1]:.3f}, "
                            f"{np.degrees(pose[2]):.1f} deg), wrist silhouette IoU {iou:.2f}")
            if iou >= FALLBACK_IOU and (best is None or iou > best[0]):
                best = (iou, fitted)
        if best is not None:
            break
    if best is None:
        st.notes.append(f"fixture fallback: no confirmed pose (keypoints at >= {FALLBACK_CONFS[-1]} per view: {seen})")
        return None
    return tuple(float(v) for v in best[1])
