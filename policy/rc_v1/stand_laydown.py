"""Never decline a leaning bolt in the stand family (RC_STAND_LAYDOWN=1): lay it flat, look again, stand it.

hidden_stand declines a leaning bolt ("a leaning bolt needs a lay-flat and re-pick"). Here such a bolt (M24 or M30;
not the M16, whose leaning grasp met the block at 233-268 N) is picked with Keanu's proven leaning tray grasp
(bolt_strategies.plan_leaning_bolt, released tilted so it falls over) and laid flat on the table 9 cm out from the
block face it leans on, clear of the fixture. When that plan ends, the arm goes back to the home look pose and the
same goal is looked at again: the bolt now lies, and the usual lying stand-in-tray plan runs. Once per goal; a
lay-down that stops on the way (a blocked pick) is not tried again.

The plan is made from the silhouette fit's pose of the bolt (head and tip in 3D), also in plain-stand mode: on
cand-0157-b's mask-rule pose the hanging bolt met the table ~5 cm early (420 N, stand_30 0). From natalie/check-retry
(check_retry.lay_down), which converted stand_24/30 leaning starts 0, 5, 7 public and 7 eval with no force over 150 N.
"""
from __future__ import annotations

import os

import numpy as np

from . import bolt_strategies as bs
from .geometry import CELL, seat_local

STAND_LAYDOWN = os.environ.get("RC_STAND_LAYDOWN", "1") == "1"   # on: eval stand 0:8 15 -> 17, 61.0 -> 67.8, F>150 2 -> 2
NO_LEAN_LAY = ("bolt_m16x50",)
MIN_STEPS_LEFT = 650     # the lay-down (~250 steps), the return home and the lying stand plan (~350)
DROP_OUT = 0.09          # metres out from the block face the bolt leans on
DROP_CLEAR = 0.07        # the laid bolt's middle at least this far outside the block footprint
FOOT_MARGIN, TRAY_MARGIN = 0.02, 0.01
REACH = (0.33, 0.84)     # drop spots between these distances from the base, x below 0.86


def _local(fixture, xy):
    x, y, yaw = fixture
    c, s = np.cos(-yaw), np.sin(-yaw)
    d = np.asarray(xy, float)[:2] - [x, y]
    return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])


def _off_fixture(fixture, xy) -> bool:
    local = _local(fixture, xy)
    hx, hy = CELL["half_footprint"]
    if abs(local[0]) <= hx + FOOT_MARGIN and abs(local[1]) <= hy + FOOT_MARGIN:
        return False
    tray = CELL["seats_nominal_world"]["tray"]
    nyaw = CELL["fixture_nominal"]["yaw"]
    half = np.abs(np.array([[np.cos(-nyaw), -np.sin(-nyaw)], [np.sin(-nyaw), np.cos(-nyaw)]])) @ np.asarray(tray["half"], float)
    t = seat_local("tray")
    return not (abs(local[0] - t[0]) <= half[0] + TRAY_MARGIN and abs(local[1] - t[1]) <= half[1] + TRAY_MARGIN)


def _gap(fixture, xy) -> float:
    out = np.maximum(np.abs(_local(fixture, xy)) - np.asarray(CELL["half_footprint"], float), 0.0)
    return float(np.linalg.norm(out))


def drop_spots(fixture, tgt) -> list:
    """Table spots for the laid bolt's middle: out from the block face, pushed out of the footprint, within reach."""
    x, y, yaw = fixture
    face = np.array([np.cos(yaw), np.sin(yaw)])           # the fixture's +x face, the one bolts lean on
    along = bs.tray_axis_of(fixture)
    base = np.asarray(tgt.xy, float)[:2] + DROP_OUT * face
    centre = np.array([x, y])
    out = []
    for shift in (0.0, 0.06, -0.06, 0.12, -0.12):
        p = base + shift * along
        for _ in range(12):
            if _gap(fixture, p) >= DROP_CLEAR and _off_fixture(fixture, p):
                break
            radial = p - centre
            p = p + 0.02 * radial / max(np.linalg.norm(radial), 1e-6)
        r = float(np.linalg.norm(p))
        if (_gap(fixture, p) >= DROP_CLEAR and _off_fixture(fixture, p) and REACH[0] <= r <= REACH[1]
                and p[0] <= 0.86 and -0.50 <= p[1] <= 0.36):
            out.append(p)
    return out[:3]


def plan(pol, st, q, tgt, views, cams, step: int, why: str):
    """Stages that lay a declined leaning bolt flat for a re-look of the same goal, or None (the goal is skipped)."""
    if not STAND_LAYDOWN or st.fixture is None or tgt is None or getattr(st, "sl_laid", None) == st.gi:
        return None
    if tgt.part_id in NO_LEAN_LAY or tgt.part_id not in bs.DRAWINGS or 1200 - step < MIN_STEPS_LEFT:
        return None
    try:   # the silhouette fit's pose (head and tip in 3D), even in plain-stand mode
        posed = pol._silhouette_posed(st, tgt, views, cams)
    except Exception:
        posed = tgt
    fitted = getattr(posed, "pose_source", None) == "silhouette" or getattr(posed, "detector", None) == "classical"
    if not fitted or posed.pose != bs.LEANING or posed.head_xyz is None or posed.tip_xyz is None:
        st.notes.append(f"goal {st.gi}: stand lay-down: no confident leaning silhouette pose for {tgt.part_id}")
        return None
    st.sl_laid = st.gi
    for drop in drop_spots(st.fixture, posed):
        try:
            stages = bs.plan_leaning_bolt(pol.kin, q, posed, np.r_[drop, 0.0], st.fixture, feel=False)
        except (ValueError, KeyError, TypeError) as exc:
            st.notes.append(f"goal {st.gi}: stand lay-down at ({drop[0]:.2f}, {drop[1]:.2f}) not planned ({exc})")
            continue
        st.sl_relook = True
        st.target = posed
        st.notes.append(f"goal {st.gi}: stand lay-down: {why}; laying the leaning {posed.part_id} flat at "
                        f"({drop[0]:.2f}, {drop[1]:.2f}), then looking again")
        return stages
    return None
