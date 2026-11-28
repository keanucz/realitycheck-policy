"""Washer around a standing bolt, wherever the two parts are on the table (rc_v1's ring skill, perception side).

hidden_ring.py planned the whole task from the first look: the washer was picked and the bolt was approached
at the positions a side camera gave (about 5 mm at best, several cm for a standing bolt), and a part outside
the first views ended the goal. Off the practice pads that lost 23 of 32 starts (experiments/integration/
ring_offpad_README.md). This module keeps the motion and replaces the positions:

  1. search     a required part missing from the first look: the wrist camera looks over the far half of the
                table from SEARCH_POSES (network first, then the classical silhouette detector).
  2. bolt top   the wrist camera is brought over the standing bolt and the bolt's silhouette model (standing,
                known size) is fitted to its blob in that exact view: xy of the shank, up to TOP_LOOKS times.
  3. washer     rc_v1's usual approach, wrist refine and pick (policy.py "approach" / "pick"), with the fingers
                closing in a direction that keeps them off the fixture block and inside the safety box.
  4. place      hidden_ring's carry / align / lower / release, from where the pads really closed.

The router asks on_pads() at step 0: ring_act (which knows the practice positions only) gets the episode only
when the washer and the bolt are both seen on practice pads; everything else is rc_v1's.
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import bolt_strategies as bs
from . import hidden_ring as hr
from .geometry import CELL
from .strategy import BOX_HI, HOVER_Z, Stage, pick_stages, tool_rotation

RING_LOOK = os.environ.get("RC_RING_LOOK", "1") == "1"
RING_PAD_CHECK = os.environ.get("RC_RING_PAD_CHECK", "1") == "1"

# World xy of the three practice-matrix pads the ring tasks spawn on (task json xy + the engine's layout shift
# (-0.066, -0.141); the tasks swap parts between pads and jitter each by +-17 mm per axis).
PADS = np.array([[0.624, -0.311], [0.604, -0.501], [0.814, -0.301]])
PAD_TOL = 0.045            # metres: 24 mm jitter diagonal + the first look's error on a standing bolt (see README)
SEARCH_POSES = ((0.80, -0.25, 0.30), (0.80, 0.12, 0.30))   # grip point: the wrist view then covers x 0.32..0.97
TOP_LOOK_HEIGHT = 0.24     # wrist camera this far above the bolt's tip
TOP_LOOK_ROW = 110.0       # image row the tip is aimed at (straight down is row 53, the optical axis row 180)
TOP_LOOKS = 2
TOP_WITHIN = 0.08          # metres: a fitted bolt further than this from the earlier estimate is another part
TOP_MIN_IOU = 0.75         # overlap of the standing model with the blob (real standing bolts: 0.88 to 0.93)
SURE_IOU = 0.80            # ... and the overlap at which a blob anywhere in a wrist view is taken for the bolt
NOT_THE_WASHER = 0.03      # metres: a fit this close to the washer is the washer's own blob
THREAD_STEP, THREAD_STEPS = 0.008, 4   # the ring goes over the tip in short slow steps (M30: 2 mm of play)
TOP_AGAIN = 0.004          # metres: a first look that moved the bolt more than this is repeated from above it
REACH_X = float(BOX_HI[0]) - 0.004   # the tool flange must stay inside the safety box
FINGER_SPAN = 0.052        # metres from the pinch to a finger's outer face, gripper open
FIXTURE_CLEAR = 0.030      # fingers closer to the block than this make the grasp turn


def bolt_tip_z(part_id: str) -> float:
    b = CELL["parts"][part_id]
    return float(b["head_local_x"] + 0.5 * b["head_height"] - b["tip_x"])


def standing(bolt):
    """The bolt reconstructed as standing on its head (the instruction says so), as policy.py did inline."""
    if bolt is None:
        return None
    if bolt.head_px is not None and bolt.camera is not None:
        drw = bs.DRAWINGS[bolt.part_id]
        h3, t3 = bs._cut(bolt.camera, bolt.head_px, bolt.tip_px, drw, 0.0, 0.0)
        xy = 0.5 * (np.asarray(h3)[:2] + np.asarray(t3)[:2])
        bolt.head_xyz, bolt.tip_xyz = np.r_[xy, h3[2]], np.r_[xy, t3[2]]
        bolt.xy = xy
    bolt.pose = bs.STANDING
    return bolt


def look_target(kin, q, rot, point, height: float, row: float) -> np.ndarray:
    """Grip-point target (tool frame `rot`) that puts the wrist camera `height` above `point` with `point` on
    image row `row` of the middle column."""
    kin.set_joints(q)
    now, grip = kin.rotation(), kin.grip_point(1.0)
    cam = kin.wrist_camera(q)
    offset = now.T @ (cam.pos - grip)            # camera position and axes in the tool frame (it is bolted on)
    axes = now.T @ cam.rot
    ray = np.asarray(rot, float) @ axes @ np.array([0.0, ((cam.h - 1) / 2 - row) / cam.f, -1.0])
    cam_pos = np.asarray(point, float) - ray * (height / -ray[2])
    return cam_pos - np.asarray(rot, float) @ offset


def _standing_fits(image_rgb, cam, part_id: str, fixture=None, avoid_xy=None):
    """Every metal blob of a wrist frame the standing model of `part_id` explains: (xy, head, tip, iou) each."""
    from . import fallback_detect as fd
    size = part_id.split("_")[1].split("x")[0]
    if size not in fd.BOLTS:
        return []
    bgr = np.ascontiguousarray(np.asarray(image_rgb)[..., ::-1])
    solids, head, tip = fd.bolt_model(size, np.array([0.0, 0.0, -1.0]))
    mid = 0.5 * (head + tip)
    out = []
    for blob in fd.find_blobs(bgr, cam, fixture):
        if blob.hole > fd.HOLE_MAX_BOLT:       # a ring shows its hole: not a bolt
            continue
        iou, pix = fd._render(cam, solids, mid, blob, (head, tip))
        if not pix:
            continue
        fit = fd.refine(cam, blob, {"kind": "bolt", "size": size, "pose": "standing", "model_px": pix[2],
                                    "z": float(mid[2]), "yaw": 0.0, "elev": -math.pi / 2})
        pts = fit.get("points")
        if pts is None or fit["iou"] < TOP_MIN_IOU:
            continue
        xy = np.asarray(pts["tip"], float)[:2]
        if avoid_xy is not None and np.linalg.norm(xy - np.asarray(avoid_xy, float)[:2]) < NOT_THE_WASHER:
            continue
        out.append((xy, np.asarray(pts["head"], float), np.asarray(pts["tip"], float), float(fit["iou"])))
    return out


def standing_fit(image_rgb, cam, part_id: str, near_xy, fixture=None, within: float = TOP_WITHIN, avoid_xy=None):
    """The standing bolt `part_id` in a wrist frame: its silhouette model fitted in x and y to the metal blob
    that explains it best near `near_xy`. Returns (xy, head_xyz, tip_xyz, iou) or None."""
    best = None
    for xy, head, tip, iou in _standing_fits(image_rgb, cam, part_id, fixture, avoid_xy):
        gap = float(np.linalg.norm(xy - np.asarray(near_xy, float)))
        if gap <= within and (best is None or iou - gap / 0.3 > best[0]):
            best = (iou - gap / 0.3, xy, head, tip, iou)
    return None if best is None else best[1:]


def standing_search(image_rgb, cam, pids, fixture=None, avoid_xy=None):
    """A standing bolt of one of `pids` anywhere in a wrist frame, when the standing model explains a blob
    almost fully (SURE_IOU): a PartEstimate at the fitted pose, or None."""
    from .perception import PartEstimate
    best = None
    for pid in pids:
        for xy, head, tip, iou in _standing_fits(image_rgb, cam, pid, fixture, avoid_xy):
            if iou >= SURE_IOU and (best is None or iou > best[4]):
                best = (pid, xy, head, tip, iou)
    if best is None:
        return None
    est = PartEstimate(best[0], best[1], np.array([1.0, 0.0]), "wrist", best[4])
    est.pose, est.head_xyz, est.tip_xyz, est.detector, est.pose_source = bs.STANDING, best[2], best[3], "classical", "silhouette"
    return est


def seen_by_wrist(pol, st, image_rgb, cam, pids):
    """The most confident part with one of `pids` in a wrist frame: the network, else the classical detector."""
    views, cams = {"wrist": image_rgb}, {"wrist": cam}
    found = [e for pid in pids for e in pol.perc.find_all(pid, views, cams, order=("wrist",))]
    if not found:
        try:
            found = [e for e in pol.perc.classical_parts(views, cams, st.fixture, order=("wrist",),
                                                         deadline=getattr(pol, "_deadline", None))
                     if e.part_id in pids and not e.truncated]
        except Exception as exc:   # the fallback must never stop the episode
            st.notes.append(f"goal {st.gi}: wrist search classical look failed ({type(exc).__name__})")
            found = []
    return max(found, key=lambda e: e.conf) if found else None


def grasp_axis(xy, fixture) -> np.ndarray:
    """axis_xy for the washer pick (the fingers close across it): the usual [1, 0] unless a finger would come
    down within FIXTURE_CLEAR of the fixture block, then the direction that leaves the block most room."""
    default = np.array([1.0, 0.0])
    if fixture is None:
        return default
    from . import fallback_detect as fd

    def room(axis):
        closing = np.array([-axis[1], axis[0]])
        return min(fd.block_distance(fixture, np.asarray(xy, float) + s * FINGER_SPAN * closing) for s in (1, -1))

    if room(default) >= FIXTURE_CLEAR:
        return default
    options = [np.array([math.cos(a), math.sin(a)]) for a in np.radians((0.0, 90.0, 45.0, 135.0))]
    return max(options, key=room)


def pinch(part, axis) -> tuple[np.ndarray, np.ndarray]:
    """Where to close on the washer: its centre, pulled back inside the safety box when it lies beyond it."""
    xy = np.asarray(part.xy, float).copy()
    xy[0] = min(xy[0], REACH_X)
    return xy, np.asarray(axis, float)


def place_stages(kin, q, washer, bolt, grasp_rot, grasp_point) -> list[Stage]:
    """hidden_ring's carry / align / lower / release / retreat, from where the pads really closed."""
    w = CELL["parts"][washer.part_id]
    b = CELL["parts"][bolt.part_id]
    if not (b["diameter"] < w["hole"] < b["across_flats"]):
        raise ValueError(f"{washer.part_id} does not fit over {bolt.part_id}'s shank under its head")
    base_xy, under_head_z, tip_z = hr.bolt_heights(bolt)
    grasp_rot, grasp_point = np.asarray(grasp_rot, float), np.asarray(grasp_point, float)
    thick = max(w.get("thickness") or 0.0, 0.003)
    c_tool = grasp_rot.T @ (np.r_[np.asarray(washer.xy, float), 0.5 * thick] - grasp_point)
    c_tool[1] = 0.0      # the closing pads centre the ring between them, whatever the estimate said

    def gp_for_centre(z: float) -> np.ndarray:
        return np.r_[base_xy, z] - grasp_rot @ c_tool

    high = gp_for_centre(tip_z + hr.CLEAR_ABOVE_TIP)
    high[2] = max(high[2], HOVER_Z)
    drop = gp_for_centre(under_head_z + hr.DROP_ABOVE_HEAD)
    align = gp_for_centre(tip_z + hr.ALIGN_ABOVE_TIP)
    # "reached" lets go of a stage 4 mm out and the old plan then crossed the tip at full speed: an M30 shank
    # leaves the ring 2 mm of play and the ring ended up hung on the tip. Come to rest over the tip first, then
    # pass it in short steps.
    thread = [Stage(f"thread-{i}", gp_for_centre(tip_z + hr.ALIGN_ABOVE_TIP - (i + 1) * THREAD_STEP), grasp_rot, 0.0,
                    3, "count") for i in range(THREAD_STEPS)]
    return [Stage("carry", high, grasp_rot, 0.0, 240, "reached"),
            Stage("align", align, grasp_rot, 0.0, 120, "reached"),
            Stage("align-settle", align, grasp_rot, 0.0, 8, "count"), *thread,
            Stage("lower", drop, grasp_rot, 0.0, 110, "reached"),
            Stage("release", drop, grasp_rot, 1.0, 25, "count"),
            Stage("retreat", high, grasp_rot, 1.0, 80, "count")]


# ------------------------------------------------------------------ the episode flow (called from policy.py)
def _fmt(xy) -> str:
    return f"({float(xy[0]):.3f}, {float(xy[1]):.3f})"


def _bolt_goal(goal: dict) -> dict:
    return {"shape": "bolt", "size": goal.get("on_size"), "size_mm": goal.get("on_mm"), "near": None}


def _bolt_pids(goal: dict) -> tuple:
    pids = ("bolt_m24x70", "bolt_m30x100")       # the bolts an M33 washer fits around
    if goal.get("on_mm"):
        pids = tuple(p for p in pids if f"_m{goal['on_mm']}" in p) or pids
    return pids


def _down(pol, q) -> np.ndarray:
    pol.kin.set_joints(q)
    return tool_rotation(np.array([1.0, 0.0]), pol.kin.rotation())


def begin(pol, st, obs, q, views, cams) -> dict:
    """From the look phase, with the washer already chosen into st.target (or None): choose the bolt, then
    search for what is missing, or go and measure the bolt top."""
    goal = st.goals[st.gi]
    bolt = pol._choose(_bolt_goal(goal), views, cams, st.fixture)
    st.notes.extend(f"goal {st.gi}: {msg}" for msg in pol.classical_notes)
    bolt = standing(bolt)
    st.ring = {"bolt": bolt, "search": 0, "looks": 0, "retry": 0, "sure": False, "side": None}
    st.mover.after_lift = bs.holding
    try:   # the exact wrist view first: a blob there that the standing model explains is the bolt
        sure = standing_search(views.get("wrist"), pol.kin.wrist_camera(q), _bolt_pids(goal), st.fixture,
                               None if st.target is None else st.target.xy) if "wrist" in views else None
    except Exception as exc:   # an improvement only
        sure = None
        st.notes.append(f"goal {st.gi}: standing search failed ({type(exc).__name__}: {exc})")
    if sure is not None:
        if bolt is None or np.linalg.norm(np.asarray(bolt.xy, float) - sure.xy) > 0.03:
            st.notes.append(f"goal {st.gi}: standing {sure.part_id} fitted in the wrist view at {_fmt(sure.xy)} "
                            f"(overlap {sure.conf:.2f}) replaces the first estimate")
        bolt = st.ring["bolt"] = sure
        st.ring["sure"] = True
    st.notes.append(f"goal {st.gi}: ring first look: washer "
                    f"{_fmt(st.target.xy) + ' ' + st.target.source if st.target is not None else 'not found'}, bolt "
                    f"{bolt.part_id + ' ' + _fmt(bolt.xy) + ' ' + bolt.source if bolt is not None else 'not found'}")
    return _advance(pol, st, obs, q)


def _advance(pol, st, obs, q) -> dict:
    ring = st.ring
    if st.target is None or ring["bolt"] is None:
        if ring["search"] >= len(SEARCH_POSES):
            missing = "washer" if st.target is None else "standing bolt"
            st.notes.append(f"goal {st.gi}: ring declined ({missing} not found after the wrist search), skipping")
            pol._next_goal(st)
            return pol._hold()
        pose, rot = np.asarray(SEARCH_POSES[ring["search"]], float), _down(pol, q)
        st.mover.load([Stage("ring-search", pose, rot, 1.0, 220, "reached"),
                       Stage("ring-search-still", pose, rot, 1.0, 4, "count")])
        st.phase = "ring_search"
        return pol._act(st, obs)
    if ring["looks"] < TOP_LOOKS and not ring.get("top_done"):
        bolt, rot = ring["bolt"], _down(pol, q)
        tip_z = bolt_tip_z(bolt.part_id)
        over = look_target(pol.kin, q, rot, np.r_[np.asarray(bolt.xy, float), tip_z], TOP_LOOK_HEIGHT, TOP_LOOK_ROW)
        over[0], over[2] = min(over[0], REACH_X), max(over[2], tip_z + 0.06)
        st.mover.load([Stage("ring-top", over, rot, 1.0, 220, "reached"),
                       Stage("ring-top-still", over, rot, 1.0, 4, "count")])
        st.phase = "ring_top"
        return pol._act(st, obs)
    goal = st.goals[st.gi]
    goal["ring_axis"] = grasp_axis(st.target.xy, st.fixture)
    if abs(goal["ring_axis"][1]) > 1e-6:
        st.notes.append(f"goal {st.gi}: washer next to the fixture, fingers turned to close across "
                        f"{_fmt(goal['ring_axis'])}")
    st.mover.load(pick_stages(pol.kin, q, *pinch(st.target, goal["ring_axis"]))[:1])
    st.phase = "approach"
    return pol._act(st, obs)


def step(pol, st, obs, q, opening):
    """One control step of the ring_search / ring_top phases: an action while the arm is moving, then the look."""
    a = st.mover.action(q, opening, st.q_cmd)
    if a is not None:
        return pol._out(a)
    from .perception import decode_jpeg
    image, cam, ring, goal = decode_jpeg(obs["images"]["wrist"]), pol.kin.wrist_camera(q), st.ring, st.goals[st.gi]
    if st.phase == "ring_washer_relook":
        from . import fallback_detect as fd
        previous = np.array(st.target.xy, dtype=float)
        bgr = np.ascontiguousarray(image[..., ::-1])
        size = st.target.part_id.split("_")[1]
        # Fit only a flat washer with the requested outside diameter and a visible hole.
        # A closer wrist view also covers washers shifted by the missed grasp.
        matches = []
        for blob in fd.find_blobs(bgr, cam, st.fixture):
            if blob.truncated or blob.ring < fd.HOLE_MIN_WASHER:
                continue
            hyps = [h for h in fd._round_hypotheses(cam, blob) if h["kind"] == "washer" and h["size"] == size]
            if not hyps:
                continue
            fit = fd.best_pose(cam, blob, hyps, "washer", size, st.fixture)
            if fit.get("points") is None or fit["iou"] < 0.76:
                continue
            xy = np.asarray(fit["points"]["centre"], float)[:2]
            gap = np.linalg.norm(xy - previous)
            if gap <= 0.13:
                matches.append((float(fit["iou"]) - gap, xy))
        if matches:
            st.target.xy = max(matches, key=lambda match: match[0])[1]
            st.notes.append(f"goal {st.gi}: washer reacquired from overhead, moved {np.linalg.norm(st.target.xy - previous)*1000:.0f} mm")
        else:
            st.notes.append(f"goal {st.gi}: overhead view found no matching washer")
        goal["ring_axis"] = grasp_axis(st.target.xy, st.fixture)
        st.mover.load(pick_stages(pol.kin, q, *pinch(st.target, goal["ring_axis"]))[:1])
        st.phase = "approach"
        return pol._act(st, obs)
    if st.phase == "ring_search":
        ring["search"] += 1
        if st.target is None:
            st.target = seen_by_wrist(pol, st, image, cam, ("washer_m33",))
        if ring["bolt"] is None:
            avoid = None if st.target is None else st.target.xy
            ring["bolt"] = standing_search(image, cam, _bolt_pids(goal), st.fixture, avoid)
            ring["sure"] = ring["bolt"] is not None
            if ring["bolt"] is None and ring["side"] is None:
                ring["bolt"] = standing(seen_by_wrist(pol, st, image, cam, _bolt_pids(goal)))
            if ring["bolt"] is None and ring["side"] is not None and ring["search"] >= len(SEARCH_POSES):
                ring["bolt"], ring["top_done"] = ring["side"], True   # nothing better: the unconfirmed estimate
                st.notes.append(f"goal {st.gi}: no standing bolt in the wrist search, keeping the first estimate")
        bolt = ring["bolt"]
        st.notes.append(f"goal {st.gi}: wrist search {ring['search']}: washer "
                        f"{_fmt(st.target.xy) if st.target is not None else 'not found'}, bolt "
                        f"{bolt.part_id + ' ' + _fmt(bolt.xy) if bolt is not None else 'not found'}")
        return _advance(pol, st, obs, q)
    bolt = ring["bolt"]
    ring["looks"] += 1
    try:
        fit = standing_fit(image, cam, bolt.part_id, bolt.xy, st.fixture,
                           avoid_xy=None if st.target is None else st.target.xy)
    except Exception as exc:   # an improvement only: never let it cost the goal
        fit = None
        st.notes.append(f"goal {st.gi}: bolt top fit failed ({type(exc).__name__}: {exc})")
    if fit is None:
        if not ring["sure"] and ring["side"] is None and ring["search"] < len(SEARCH_POSES):
            st.notes.append(f"goal {st.gi}: no standing bolt at {_fmt(bolt.xy)} (look {ring['looks']}): the first "
                            f"estimate is wrong, searching with the wrist")
            ring["side"], ring["bolt"], ring["looks"] = bolt, None, 0
            return _advance(pol, st, obs, q)
        st.notes.append(f"goal {st.gi}: bolt top not found by the wrist (look {ring['looks']}), keeping {_fmt(bolt.xy)}")
        ring["top_done"] = True
    else:
        xy, head, tip, iou = fit
        moved = float(np.linalg.norm(xy - np.asarray(bolt.xy, float)))
        bolt.xy, bolt.head_xyz, bolt.tip_xyz, bolt.source, ring["sure"] = xy, head, tip, "wrist", True
        st.notes.append(f"goal {st.gi}: bolt top by wrist (look {ring['looks']}): {_fmt(xy)}, moved "
                        f"{moved * 1000:.0f} mm, overlap {iou:.2f}")
        ring["top_done"] = moved <= TOP_AGAIN
    return _advance(pol, st, obs, q)


def after_pick(pol, st, q, opening):
    """After the pick: the place stages, or None when the washer is not in the hand (one more try, then skip)."""
    if not bs.holding(opening):
        if st.ring["retry"] < 1:
            st.ring["retry"] += 1
            st.notes.append(f"goal {st.gi}: washer not in the hand, looking and picking once more")
            rot = _down(pol, q)
            over = look_target(pol.kin, q, rot, np.r_[st.target.xy, 0.003], 0.29, 155.)
            over[0] = min(over[0], REACH_X)
            st.mover.load([Stage("washer-relook", over, rot, 1., 160, "reached"),
                           Stage("washer-relook-still", over, rot, 1., 4, "count")])
            st.phase = "ring_washer_relook"
            return None
        st.notes.append(f"goal {st.gi}: washer not in the hand after the second pick, skipping")
        pol._next_goal(st)
        return None
    try:
        return place_stages(pol.kin, q, st.target, st.ring["bolt"], st.grasp_rot, st.grasp_point)
    except (ValueError, KeyError, TypeError) as exc:
        st.notes.append(f"goal {st.gi}: ring plan declined ({exc}), skipping")
        pol._next_goal(st)
        return None


# ------------------------------------------------------------------ the router's question at step 0
def nearest_pad(xy) -> tuple[int, float]:
    gaps = np.linalg.norm(PADS - np.asarray(xy, float)[:2], axis=1)
    return int(np.argmin(gaps)), float(gaps.min())


def on_pads(rc, obs, tol: float = PAD_TOL) -> tuple[bool, str]:
    """(are the washer and the standing bolt both on practice pads, the note for the log), from the first
    images alone: rc_v1's own first look (fixture, cameras, part choice), before the arm moves."""
    from .instructions import parse_goals
    from .perception import nominal_cameras
    from .policy import GOAL_IMAGES, EpisodeState, supported
    q = np.asarray(obs["proprio"]["joint_pos"], float)
    scratch = EpisodeState()
    goals = [g for g in parse_goals(str(obs.get("instruction", ""))) if supported(g)]
    if GOAL_IMAGES:   # as rc_v1's plan phase: the goal pictures say which washer is the one to move
        goals = rc._goals_from_pictures(scratch, obs, q, goals)
    goals = [g for g in goals if g["shape"] == "washer" and g.get("on") == "bolt"]
    if not goals:
        return False, "ring scene: no washer-on-bolt goal parsed"
    views, cams = rc._look_cameras(scratch, obs, q)
    if rc.fixture_refiner is not None and scratch.fixture is not None:
        nominal = nominal_cameras(rc.kin.wrist_camera(q))
        cams["right"] = rc.fixture_refiner.calibrate_right(views.get("right"), nominal["right"], scratch.fixture,
                                                           cams["right"])
    washer = rc._choose(goals[0], views, cams, scratch.fixture)
    bolt = standing(rc._choose(_bolt_goal(goals[0]), views, cams, scratch.fixture))
    if "wrist" in views:
        sure = standing_search(views["wrist"], rc.kin.wrist_camera(q), _bolt_pids(goals[0]), scratch.fixture,
                               None if washer is None else washer.xy)
        bolt = sure if sure is not None else bolt
    if washer is None or bolt is None:
        return False, (f"ring scene: washer {'seen' if washer is not None else 'not seen'}, bolt "
                       f"{'seen' if bolt is not None else 'not seen'} in the first look: off the pads")
    (wp, wd), (bp, bd) = nearest_pad(washer.xy), nearest_pad(bolt.xy)
    ok = wd <= tol and bd <= tol and wp != bp
    return ok, (f"ring scene: washer {_fmt(washer.xy)} {wd * 1000:.0f} mm from pad {wp}, bolt {_fmt(bolt.xy)} "
                f"{bd * 1000:.0f} mm from pad {bp} (tolerance {tol * 1000:.0f} mm): {'on' if ok else 'off'} the pads")
