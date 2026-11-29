"""Router: one submission, several camera-only policies. Each episode goes, whole, to the policy that is better
at its task family, decided from the instruction text only (rc_v1's parse_goals; never the task id).

  family  instruction (parse_goals)                                         owners (ROUTES, measured below)
  ring    one goal: a washer onto / around a bolt (on == "bolt")            ring_act
  stand   one goal: a bolt standing on its head in the tray                 rc_v1
  stack   a washer over a bore, then a bolt through it                      lean_stack
  m36     any goal puts an M36 nut in its pocket (pocket_36, pair_*_36)     rc_v1 (pocket_act ready)
  pair    a bolt into its bore and a nut into its pocket, both named by size  rc_v1
  tray    every goal is a part into the tray (no pose, no stack)            rc_v1
  other   the public fixture task (size rules), bore, pocket, ambiguous or empty  rc_v1

ROUTES is the table: each family lists owners in order of preference, and the first one that loaded and
accepts the instruction gets the episode (rc_v1 always accepts). Delegates (a delegate that fails to load is
skipped, its families fall to the next owner):
  tika_v3     VisionIKPolicyV3, policy/tika_v3 (tikadevin/modal-vla-ik @cc68846)
  ring_act    jooncodex's ring ACT, policy/ring_act (c3d42e5); takes only what its own is_ring() accepts
  pocket_act  jooncodex's M36 pocket specialist, policy/pocket_act (661671d); takes only M36-nut goals
  stack_act   jooncodex's washer-then-bolt stack specialist, policy/stack_act (stack-83e402b)
  stack_goal  its goal-view successor, policy/stack_goal (goal-stack-f215cd0)
  lean_stack  its successor with leaning-bolt face scan, policy/lean_stack (lean-stack-da1ca2d)
  posefit     Tika's PoseFitPolicy, policy/posefit (tika-22fa952, #200): wrist survey, YOLO-seg masks, 3D pose fit,
              GeneralController; his code byte-identical apart from its sys.path line (now its own folder).
              It runs through PassThrough, not SafetyFilter: its chunks go out unchanged (see PassThrough).
  rc148       #148's scripted policy exactly (snowcodeer 58fc8df policy/rc_v1, weights 0967484 rc_v1/ = b8a4275's
              by sha256), policy/rc148, its NataliePolicyV1 called directly as #148's router called it (PassThrough,
              no step-0 decline: it reads any instruction and its own goal pictures)
RC_ROUTER_TABLE="ring=ring_act>tika_v3,stack=tika_v3" overrides rows (testing only).

Every delegate runs behind SafetyFilter (rc_v1 itself already moves through Mover): it may return a joint_delta
or an action_chunk; the router sends one element per control step, tracking the engine's command
q_cmd = HOME + every delta actually sent, and passes each step through rc_v1's Mover._safe (the command's lead
over the measured joints is capped so the flange speed through the Jacobian stays under 0.45 m/s, J1/J3 keep
their margins, every joint origin stays inside the safety box). A stalled arm therefore cannot build up a
command that then snaps it past the 0.6 m/s protective stop. A step the filter shortens is made up later: the
filter follows the delegate's own command trajectory (or, for tika_v3, re-syncs its command before it plans).

Weights (RC_WEIGHTS_DIR, /weights when judged):
  rc_v1/part_seg.pt, rc_v1/fixture_pose.pt, rc_v1/bolt_size_model.json      rc_v1 (and tika_v3, see below)
  ring_act/{ring_act.pt, act.pt, wrist.pt, landmarks.npz, size.npz, inference.json}    ring_act
  pocket_act/m36_pose.pt                                                    pocket_act
  stack_act/stack_pose.npz                                                  stack_act
  lean_stack/{m36_pose.pt, m30_pose.pt, stack_pose.npz, stack_goal.npz, face_scan.npz}   lean_stack
  rgb_seg_best.pt (at the root: posefit's find_yolo_weights takes it by name before any rglob)  posefit
VisionIKPolicyV3 uses the same 14-class YOLO11s-seg as rc_v1/part_seg.pt (sha256 891b8b1b), so it shares
rc_v1's loaded model instead of a second copy.

Specialist fallback (integration A). A specialist gets an episode only on positive evidence, and rc_v1 (which
has the goal reader) gets everything unclear:
  words     specialist_evidence(): the instruction must name the specialist's task and nothing else (no third
            part, no other seat, no negation, no pose that belongs to another family).
  step 0    RouterPolicy._decline(), before the specialist is called and so before the arm has moved: the arm
            is at home, the views the specialist reads are present, its own precondition holds (ring_act:
            is_ring; lean_stack: its _stack_size bore check, words or goal view, 24 or 30), and rc_v1's goal
            reader, when it reads the goal pictures at all, sees the same task. Otherwise the episode is rc_v1's
            from that same step, noted "route: <specialist> declined (<why>) -> rc_v1".
  later     a specialist that raises or returns no usable action: at step 0 rc_v1 starts at once; after the
            arm has moved the router first opens the hand, lifts and returns to the home look pose (rc_v1
            reads the goal pictures only from there), then rc_v1 plans as at a first step.
"""
from __future__ import annotations

import os
import re
import time
from typing import Any, Callable

import numpy as np

try:
    from rc_sdk.policy import Policy
except ImportError:  # pragma: no cover
    Policy = object

from .rc_v1 import goal_reader as gr
from .rc_v1 import policy as rc_policy
from .rc_v1.geometry import CELL
from .rc_v1.instructions import parse_goals
from .rc_v1.perception import decode_jpeg
from .rc_v1.policy import EpisodeState, NataliePolicyV1, supported
from .rc_v1.strategy import J1_RANGE, J3_RANGE, Mover, Stage

HOME_Q = np.asarray(CELL["home_q"], float)
MAX_DELTA = 0.05
CATCHUP_TOL = 0.002        # rad: a non-synced delegate is asked again once the command is this close to its own
CATCHUP_MAX_STEPS = 60     # at most this many catch-up steps in a row (contact can keep the command short)
HOME_TOL = 0.02            # rad: the arm counts as at home (where the goal pictures were taken) within this
RETURN_LIFT_Z = 0.25       # metres: a hand-over after the arm has moved lifts the grip point this high first
VIEWS = ("left", "right", "wrist")
# The goal pictures can take an episode away from a specialist: when rc_v1's goal reader reads them and they show
# another task than the words, rc_v1 gets the episode (and follows the pictures). Pictures that are not read at
# all leave the words' route in place. RC_ROUTER_PICTURE_VETO=0 turns the picture check off (words only).
PICTURE_VETO = os.environ.get("RC_ROUTER_PICTURE_VETO", "1") == "1"

# family -> owners in order of preference: the first one that loaded and accepts the instruction gets the
# episode; rc_v1 always accepts (and takes anything no listed owner could). Chosen from measured mean points
# with 0 protective stops (Modal L40S, judged safety; natalie/router report 2026-11-28 ~20:00):
#   ring   ring_act 8/8 = 86.9 on ring_24/30 0:4 (local 7/7 = 91.5) vs rc_v1 cand-2048 82.2
#   m36    pocket_act on pocket_36 / pair_24_36 / pair_30_36 0:4: 87.0 / 42.3 / 41.0, vs rc_v1 cand-2048 87.0 /
#          24.9 / 59.0 (and 5.2 overall for rc_v1 3c5d42f): rc_v1 now, pocket_act kept as a ready delegate
#   stand  tika_v3 cc68846 4/24 = 16.3, stack 0/8 = 1.7, pair 0/16 = 1.9: below rc_v1, so V3 owns nothing
#   tray   tika_v3 92.2 vs rc_v1 3c5d42f 84.1 (900:920), level with rc_v1 cand-2048 (90.2): rc_v1
#   stack  lean_stack (da1ca2d) 9/16 = 44.1 on stack_24/30 0:8 vs rc_v1 final-2048 13dd9b3 1/16 = 7.8 on the same
#          starts, 0 stops (stack_act 83e402b: 1/16 = 9.9)
#   stack, stand  posefit (#200) on the judges' fixed starts: hidden 1 (stack) 79.83 vs ours (#174) 57.86,
#          hidden 2 (stand) 72.73 vs 46.82; on ring, pair, tray, fixture ours scored higher, so those stay
#   stand  rc148 (#148, judged hidden 2 93.57 vs posefit 72.73; wide stand starts 7/9 vs 4/9)
ROUTES = {"ring": ("rc_v1",), "stand": ("rc148",), "stack": ("posefit",), "tray": ("rc_v1",),
          "m36": ("rc_v1",), "pair": ("rc_v1",), "other": ("rc_v1",)}


def family(instruction: str) -> str:
    """The task family an instruction names, from the parsed goals alone."""
    try:
        goals = parse_goals(instruction or "")
    except Exception:
        return "other"
    return family_of(goals)


# Words that, in a ring or stack instruction, say the task is something else or more than the specialist does.
_NEGATION = r"\b(?:not|never|avoid|don't|do not|dont|instead of|rather than|except|unless)\b"
_SIDE_NOTE = r"\b(?:without|leaving|leave|keeping|keep|while|but)\b"       # what follows is about a decoy, not the task
_RING_FOREIGN = (r"\b(?:nuts?|tray|bin|box|container|pockets?|sockets?|bores?|holes?|fixture|block|lying|"
                 r"both|each|every|all|two|three|"
                 r"remove|removed|off|away|under|beneath|beside|lean|against|table|floor|bench)\b")
_STACK_FOREIGN = r"\b(?:nuts?|tray|bin|box|container|pockets?|standing|upright|stand|each|every|all)\b"


def specialist_evidence(name: str, instruction: str) -> str | None:
    """Why the words do NOT positively name this specialist's task (None: they do). Text only.

    A specialist does one thing; an instruction that is its task plus anything else, or that the parser reads
    as its task only by dropping words it did not understand, belongs to rc_v1 and its goal reader."""
    text = " ".join((instruction or "").lower().split())
    if not text:
        return "empty instruction"
    try:
        goals = parse_goals(instruction)
    except Exception as exc:
        return f"parser failed ({type(exc).__name__})"
    main = re.split(_SIDE_NOTE, text, maxsplit=1)[0]
    if re.search(_NEGATION, text):
        return "a negation in the words"
    if name == "ring_act":
        if not (len(goals) == 1 and goals[0]["shape"] == "washer" and goals[0].get("on") == "bolt"
                and not goals[0].get("seat") and not goals[0].get("pose")):
            return "not exactly one washer-onto-bolt goal"
        m = re.search(_RING_FOREIGN, main)
        if m:
            return f"the words also name '{m.group(0)}'"
        if len(re.findall(r"\b(?:washers?|rings?|spacers?)\b", main)) != 1:
            return "not exactly one washer named"
        if len(re.findall(r"\b(?:bolts?|screws?|fasteners?|studs?)\b", main)) != 1:
            return "not exactly one bolt named"
        sizes = set(re.findall(r"\bm\s*(\d{2})\b", main)) - {"33"}
        if sizes - {"24", "30"} or len(sizes) > 1 or goals[0].get("on_mm") not in (None, 24, 30):
            return f"bolt size outside the specialist's (M24, M30): {sorted(sizes)}"
        return None
    if name in ("lean_stack", "stack_goal", "stack_act"):
        if not (len(goals) == 2 and goals[0]["shape"] == "washer" and goals[0].get("seat") == "hole"
                and goals[1]["shape"] == "bolt" and goals[1].get("on") == "washer"
                and goals[1].get("seat") in (None, "hole") and not any(g.get("pose") for g in goals)):
            return "not washer-over-bore then bolt-through-washer"
        m = re.search(_STACK_FOREIGN, main)
        if m:
            return f"the words also name '{m.group(0)}'"
        if re.search(r"\b(?:bolts|screws|washers|rings|spacers|two|three)\b", main):
            return "more parts named than one washer and one bolt"
        named = {g.get(k) for g in goals for k in ("seat_mm", "size_mm")} - {None}
        if goals[0].get("size_mm") == 33:      # "the M33 washer" is the washer's own size, not the bore's
            named -= {33}
        if len(named) > 1 or named - {24, 30}:
            return f"sizes outside one of M24, M30: {sorted(named)}"
        return None
    return None


def family_of(goals: list[dict]) -> str:
    """The task family a list of goals (the parser's, or the goal reader's as parser goals) describes."""
    if not goals:
        return "other"
    if len(goals) == 1:
        g = goals[0]
        if g["shape"] == "washer" and g.get("on") == "bolt":
            return "ring"
        if g["shape"] == "bolt" and g.get("pose") == "standing" and g.get("seat") == "tray" and not g.get("on"):
            return "stand"
    if (len(goals) == 2 and goals[0]["shape"] == "washer" and goals[0].get("seat") == "hole"
            and goals[1]["shape"] == "bolt" and goals[1].get("on") == "washer"):
        return "stack"
    if any(g["shape"] == "nut" and g.get("seat") == "pocket" and 36 in (g.get("size_mm"), g.get("seat_mm"))
           for g in goals):
        return "m36"      # an M36 nut into its pocket, alone or with a bolt (pocket_36, pair_*_36)
    if (len(goals) == 2 and {g["shape"] for g in goals} == {"bolt", "nut"}
            and all(g.get("seat") == ("hole" if g["shape"] == "bolt" else "pocket") and not g.get("on")
                    and g.get("size_mm") and not g.get("size") and not g.get("near") for g in goals)):
        return "pair"     # a bolt and a nut both named by size ("the M16 bolt ... the M30 nut"); the public
        # fixture task names them by rule ("the smaller bolt", "the nut") and stays in "other"
    if all(g.get("seat") == "tray" and not g.get("pose") and not g.get("on") for g in goals):
        return "tray"
    return "other"


def routes() -> dict[str, tuple[str, ...]]:
    """ROUTES, with RC_ROUTER_TABLE="ring=ring_act>tika_v3,stack=tika_v3" rows on top (testing only)."""
    table = dict(ROUTES)
    for item in os.environ.get("RC_ROUTER_TABLE", "").split(","):
        if "=" in item:
            fam, owners = (s.strip() for s in item.split("=", 1))
            if fam in table and owners:
                table[fam] = tuple(o.strip() for o in owners.split(">") if o.strip())
    return table


class _SharedYOLO:
    """VisionIKPolicyV3's handle on rc_v1's YOLO model. Ultralytics keeps predictor arguments between calls,
    and rc_v1 sets retina_masks=True on every call, so V3's calls pin the default (False) it was built with."""

    def __init__(self, model):
        self._model = model

    def predict(self, *args, **kwargs):
        kwargs.setdefault("retina_masks", False)
        return self._model.predict(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._model, name)


def load_tika_v3(shared_yolo, weights_path: str):
    """VisionIKPolicyV3.load() with the YOLO model shared (same file, same classes) instead of a second copy
    read from RC_WEIGHTS_DIR/best.pt; everything else exactly as its load() does."""
    import ultralytics

    from .tika_v3 import vision_ik_policy as vip
    from .tika_v3.vision_ik_v3 import VisionIKPolicyV3
    pol = VisionIKPolicyV3()
    pol.kin = vip.ArmKinematics()
    pol._jt0 = np.zeros((3, pol.kin.model.nv), dtype=np.float64)
    original = ultralytics.YOLO
    ultralytics.YOLO = (lambda *_a, **_k: _SharedYOLO(shared_yolo)) if shared_yolo is not None else original
    try:
        pol.vision = vip.VisionPerception(weights_path, pol.kin)
    finally:
        ultralytics.YOLO = original
    pol.scan_q, _, _ = pol._solve_ik_bounded(pol.SCAN_POS, vip.top_down_rot(pol.SCAN_YAW), vip.HOME_Q,
                                             q_pref=vip.HOME_Q)
    return pol


def load_ring_act(weights_root: str):
    """jooncodex's ring ACT (RingACTPolicy), weights in RC_WEIGHTS_DIR/ring_act/. Its loaders read
    RC_WEIGHTS_DIR themselves, so it is pointed at that folder for the duration of load() only."""
    from .ring_act.astra_act_ring.entry import RingACTPolicy
    folder = os.path.join(weights_root, "ring_act")
    if not os.path.isfile(os.path.join(folder, "ring_act.pt")):
        raise FileNotFoundError(f"no ring_act weights in {folder}")
    before = os.environ.get("RC_WEIGHTS_DIR")
    os.environ["RC_WEIGHTS_DIR"] = folder
    try:
        pol = RingACTPolicy()
        pol.load()
    finally:
        if before is None:
            os.environ.pop("RC_WEIGHTS_DIR", None)
        else:
            os.environ["RC_WEIGHTS_DIR"] = before
    return pol


def load_pocket_act(weights_root: str):
    """jooncodex's M36 pocket specialist (PocketPolicy, a NataliePolicyV1 subclass that hands M36 nut goals to a
    wrist-survey controller). Its load() is NataliePolicyV1.load() (RC_WEIGHTS_DIR/rc_v1) plus the controller
    from RC_WEIGHTS_DIR/m36_pose.pt; here the checkpoint sits in RC_WEIGHTS_DIR/pocket_act/ instead."""
    from threading import Lock

    from .pocket_act.astra_act_pocket.controller import PocketController
    from .pocket_act.astra_act_pocket.entry import PocketPolicy
    path = os.path.join(weights_root, "pocket_act", "m36_pose.pt")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no {path}")
    pol = PocketPolicy()
    NataliePolicyV1.load(pol)
    pol.action_lock = Lock()
    pol.prototype = PocketController(path)
    return pol


def load_lean_stack(weights_root: str):
    """jooncodex's lean stack specialist (policy/lean_stack, release lean-stack-da1ca2d): LeanStackPolicy, which
    stacks on Joon's CombinedPolicy (itself a NataliePolicyV1). Its load() chain is replicated with the
    checkpoints from RC_WEIGHTS_DIR/lean_stack/ (it reads them from the weights root) and rc_v1 from
    RC_WEIGHTS_DIR/rc_v1; CombinedPolicy's ring ACT is not loaded (the router never sends it a ring
    instruction). The bundle's patched rc_v1/hidden_stack.py (policy/stack_goal/hidden_stack.py, identical in
    this bundle) stands in for rc_v1's while this policy plans, so policy/rc_v1 itself is unchanged."""
    from threading import Lock

    from .lean_stack.controller import PocketController
    from .lean_stack.lean_scan import FaceScan
    from .lean_stack.lean_stack import LeanStackPolicy
    from .lean_stack.stack_goal import StackGoal
    from .lean_stack.stackvision import StackVision
    from .rc_v1 import policy as rc_policy
    from .stack_goal import hidden_stack as stack_hk

    class RouterLeanStack(LeanStackPolicy):
        def _act(self, st, obs):
            saved = rc_policy.hk
            rc_policy.hk = stack_hk
            try:
                return super()._act(st, obs)
            finally:
                rc_policy.hk = saved

    folder = os.path.join(weights_root, "lean_stack")
    files = ("m36_pose.pt", "m30_pose.pt", "stack_pose.npz", "stack_goal.npz", "face_scan.npz")
    for f in files:
        if not os.path.isfile(os.path.join(folder, f)):
            raise FileNotFoundError(f"no {folder}/{f}")
    pol = RouterLeanStack()
    NataliePolicyV1.load(pol)                                                   # NataliePolicyV1
    pol.action_lock = Lock()                                                    # PocketPolicy
    pol.prototype = PocketController(os.path.join(folder, "m36_pose.pt"), 36)
    pol.public_nut = PocketController(os.path.join(folder, "m30_pose.pt"), 30)  # CombinedPolicy
    pol.ring = None
    pol.stack_vision = StackVision(os.path.join(folder, "stack_pose.npz"))      # StackPolicy
    pol.goal_bore = StackGoal(os.path.join(folder, "stack_goal.npz"))           # GoalStackPolicy
    pol.face_scan = FaceScan(pol.stack_vision.survey)                           # LeanStackPolicy
    with np.load(os.path.join(folder, "face_scan.npz")) as data:
        pol.face_coef = data["w"]
    return pol


def load_stack_goal(weights_root: str):
    """jooncodex's goal-view stack specialist (policy/stack_goal, f215cd0): the bore size from the goal views,
    wrist-survey washer seating, then rc_v1 for the bolt with the bundle's large-bolt hidden_stack plan.
    Its load() is NataliePolicyV1.load() plus StackVision and StackGoal from RC_WEIGHTS_DIR/stack_goal/."""
    from .stack_act.stackvision import StackVision
    from .stack_goal.goal_stack_policy import GoalStackPolicy
    from .stack_goal.stack_goal import StackGoal
    folder = os.path.join(weights_root, "stack_goal")
    for f in ("stack_pose.npz", "stack_goal.npz"):
        if not os.path.isfile(os.path.join(folder, f)):
            raise FileNotFoundError(f"no {folder}/{f}")
    pol = GoalStackPolicy()
    NataliePolicyV1.load(pol)
    pol.stack_vision = StackVision(os.path.join(folder, "stack_pose.npz"))
    pol.goal_bore = StackGoal(os.path.join(folder, "stack_goal.npz"))
    return pol


def load_stack_act(weights_root: str):
    """jooncodex's stack specialist (policy/stack_act: wrist-survey washer seating, then rc_v1 for the bolt).
    Its load() is NataliePolicyV1.load() plus StackVision from RC_WEIGHTS_DIR/stack_act/stack_pose.npz."""
    from .stack_act.stackmotion import StackPolicy
    from .stack_act.stackvision import StackVision
    path = os.path.join(weights_root, "stack_act", "stack_pose.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no {path}")
    pol = StackPolicy()
    NataliePolicyV1.load(pol)
    pol.stack_vision = StackVision(path)
    return pol


def load_posefit(weights_root: str):
    """Tika's PoseFitPolicy (policy/posefit). Its load() reads RC_WEIGHTS_DIR itself and takes
    RC_WEIGHTS_DIR/rgb_seg_best.pt by name, so it is pointed at the weights root for the duration of load()."""
    from .posefit.posefit_policy import PoseFitPolicy, find_yolo_weights
    from pathlib import Path
    path = find_yolo_weights(Path(weights_root))
    if path is None or path.name != "rgb_seg_best.pt" or path.parent != Path(weights_root):
        raise FileNotFoundError(f"posefit would load {path}, not {weights_root}/rgb_seg_best.pt")
    before = os.environ.get("RC_WEIGHTS_DIR")
    os.environ["RC_WEIGHTS_DIR"] = weights_root
    try:
        pol = PoseFitPolicy()
        pol.load()
    finally:
        if before is None:
            os.environ.pop("RC_WEIGHTS_DIR", None)
        else:
            os.environ["RC_WEIGHTS_DIR"] = before
    if pol._perc is None:
        raise RuntimeError("posefit loaded without its perception model")
    return pol


def usable_actions(out) -> list[dict]:
    """The joint_delta steps in a delegate's answer. Raises ValueError when the answer is no usable action
    (not a joint_delta or a non-empty action_chunk of them, wrong length, not finite): the router then hands
    the episode to rc_v1 instead of sending holds for a specialist that is not acting."""
    if not isinstance(out, dict) or out.get("type") not in ("joint_delta", "action_chunk"):
        raise ValueError(f"no usable action ({type(out).__name__} {out.get('type') if isinstance(out, dict) else ''})")
    acts = out.get("actions") if out["type"] == "action_chunk" else [out]
    if not isinstance(acts, (list, tuple)) or not acts:
        raise ValueError("no usable action (empty chunk)")
    for a in acts:
        values = np.asarray(a.get("values", ()) if isinstance(a, dict) else (), float)
        if values.shape != (6,) or not np.all(np.isfinite(values)) or not np.isfinite(float(a.get("gripper", 1.0))):
            raise ValueError("no usable action (values not six finite numbers)")
    return list(acts)


class FilteredEpisode:
    """One episode handed to a filtered delegate. `phase` and `notes` follow rc_v1's EpisodeState so the
    evaluation tools read both kinds alike."""

    def __init__(self, owner: str, fam: str, mover: Mover):
        self.owner, self.family, self.mover = owner, fam, mover
        self.q_cmd = HOME_Q.copy()      # the engine's target at step 0
        self.q_intent = HOME_Q.copy()   # where the delegate believes the command is (HOME + its own deltas)
        self.queue: list[tuple[np.ndarray, float]] = []
        self.cache: dict[int, dict] = {}
        self.phase = owner
        self.calls = 0
        self.steps = 0
        self.scaled = 0                 # steps the filter shortened
        self.j_clip = 0                 # steps where J1/J3 margins clipped the wanted command
        self.max_lead_speed = 0.0       # m/s, flange speed implied by the wanted lead, before the cap
        self.errors: list[str] = []
        self.grip = 1.0                 # the last gripper target sent
        self.catchup = 0                # consecutive catch-up steps (delegates without sync)
        self.catchup_steps = 0
        self.returning: Mover | None = None   # set when the specialist failed after moving: the way back home

    @property
    def notes(self) -> list[str]:
        if self.owner in ("posefit", "rc148"):
            return [f"route: {self.family} -> {self.owner}",
                    f"passthrough: {self.steps} steps in {self.calls} delegate calls, phase {self.phase}"] + self.errors
        return [f"route: {self.family} -> {self.owner}",
                f"filter: {self.steps} steps, {self.calls} delegate calls, {self.scaled} shortened, "
                f"{self.j_clip} J1/J3-clipped, {self.mover.box_holds} box holds, {self.catchup_steps} catch-up, "
                f"max wanted lead speed {self.max_lead_speed:.2f} m/s"] + self.errors


class SafetyFilter:
    """Wraps a delegate policy whose own speed limiting assumes the arm follows its command."""

    def __init__(self, delegate, kin, sync: Callable[[Any, np.ndarray], None] | None = None,
                 state_of: Callable[[Any], str] | None = None, accepts: Callable[[str], bool] | None = None):
        self.delegate, self.kin = delegate, kin
        self.sync = sync            # tell the delegate where the command really is before it plans
        self.state_of = state_of    # the delegate's own phase name, "hold" when it has finished
        self.accepts = accepts      # instruction -> whether this delegate takes it (None: every routed one)
        self.raw = False            # diagnosis only (RC_ROUTER_RAW): pass the delegate's deltas through unfiltered

    def _lead_speed(self, q: np.ndarray, lead: np.ndarray, mover: Mover) -> float:
        self.kin.set_joints(q)
        jp = np.zeros((3, self.kin.model.nv))
        self.kin.mj.mj_jacBody(self.kin.model, self.kin.data, jp, None, mover.flange)
        return float(np.linalg.norm(jp[:, :6] @ lead)) / 0.05

    def act(self, st: FilteredEpisode, obs: dict) -> dict:
        q = np.asarray(obs["proprio"]["joint_pos"], float)
        if (not st.queue and self.sync is None and st.calls and st.catchup < CATCHUP_MAX_STEPS
                and float(np.max(np.abs(st.q_intent - st.q_cmd))) > CATCHUP_TOL):
            # A delegate that keeps its own command (it cannot be re-synced) is not asked again until the real
            # command has caught up with what it believes it sent: its next look and its waypoint timing then
            # see the arm where it thinks the arm is. Bounded, in case contact keeps the command short.
            st.queue.append((st.q_intent.copy(), st.grip))
            st.catchup += 1
            st.catchup_steps += 1
        elif not st.queue:
            st.catchup = 0
            if self.sync is not None and st.calls:
                # The delegate replans from the command as it really is (it re-issues what was held back).
                self.sync(self.delegate, st.q_cmd.copy())
                st.q_intent = st.q_cmd.copy()
            out = self.delegate.act(obs)
            st.calls += 1
            # The first answer must be a usable action (else the router hands the episode to rc_v1 while the arm
            # is still at home); later answers are read as leniently as before.
            acts = usable_actions(out) if st.calls == 1 else (
                out.get("actions", []) if out.get("type") == "action_chunk" else [out])
            # Without sync the delegate keeps its own idea of the command: follow that trajectory, so a step
            # the filter shortened is made up on the next ones instead of leaving a permanent offset.
            target = st.q_intent.copy()
            for a in acts[:16]:
                target = target + np.clip(np.asarray(a.get("values", [0.0] * 6), float), -MAX_DELTA, MAX_DELTA)
                st.queue.append((target.copy(), float(np.clip(a.get("gripper", 1.0), 0.0, 1.0))))
            st.q_intent = target
            if not st.queue:
                st.queue.append((st.q_intent.copy(), 1.0))
            if self.state_of is not None:
                st.phase = self.state_of(self.delegate)
        target, grip = st.queue.pop(0)
        st.grip = grip
        want = np.clip(target - st.q_cmd, -MAX_DELTA, MAX_DELTA)
        nxt = st.q_cmd + want
        if not (J1_RANGE[0] <= nxt[0] <= J1_RANGE[1] and J3_RANGE[0] <= nxt[2] <= J3_RANGE[1]):
            st.j_clip += 1
        st.max_lead_speed = max(st.max_lead_speed, self._lead_speed(q, nxt - q, st.mover))
        dq = want.copy() if self.raw else st.mover._safe(q, want.copy(), st.q_cmd)
        if np.max(np.abs(dq - want)) > 1e-6:
            st.scaled += 1
        values = [round(float(v), 6) for v in dq]
        st.q_cmd = st.q_cmd + np.asarray(values)
        st.steps += 1
        return {"type": "joint_delta", "values": values, "gripper": grip}


class PassThrough:
    """A delegate whose answers go out unchanged, chunks included (posefit). Its own controller already caps
    the flange speed (0.28 m/s in contact, 0.34 m/s in the air), clamps every delta to MAX_JOINT_DELTA and plans
    its survey and its timing per chunk; splitting its chunks into single filtered steps changes its timing and,
    once it holds, turns each 16-step hold into 16 calls. Kept from the router: the step-0 decline, every answer
    must be a usable action (else rc_v1 takes over, after a return home once the arm has moved), and q_cmd is
    tracked (HOME + every delta sent) for that return home."""

    def __init__(self, delegate, state_of: Callable[[Any], str] | None = None):
        self.delegate, self.state_of = delegate, state_of
        self.accepts = None
        self.raw = True

    def act(self, st: FilteredEpisode, obs: dict) -> dict:
        out = self.delegate.act(obs)
        acts = usable_actions(out)
        st.calls += 1
        st.steps += len(acts)
        st.q_cmd = st.q_cmd + np.sum([np.clip(np.asarray(a["values"], float), -MAX_DELTA, MAX_DELTA)
                                      for a in acts], axis=0)
        st.q_intent = st.q_cmd.copy()
        st.grip = float(np.clip(acts[-1].get("gripper", 1.0), 0.0, 1.0))
        if self.state_of is not None:
            st.phase = self.state_of(self.delegate)
        return out


class RouterPolicy(Policy):
    """Manifest entry_point: "policy.router:RouterPolicy"."""

    def load(self) -> None:
        t0 = time.time()
        self.rc = NataliePolicyV1()
        self.rc.load()
        self.episodes: dict[str, Any] = {}
        self.route_notes: dict[str, str] = {}     # episode -> why a specialist was declined (rc_v1 logs it)
        self.routes = routes()
        self.delegates: dict[str, SafetyFilter] = {}
        self.load_errors: dict[str, str] = {}
        root = os.environ.get("RC_WEIGHTS_DIR") or "/weights"
        wanted = {o for chain in self.routes.values() for o in chain} - {"rc_v1"}
        for name in sorted(wanted):
            try:
                self.delegates[name] = self._load_delegate(name, root)
                if isinstance(self.delegates[name], SafetyFilter):
                    self.delegates[name].raw = name in os.environ.get("RC_ROUTER_RAW", "").split(",")
            except Exception as exc:  # a delegate that cannot load hands its families to the next owner
                self.load_errors[name] = f"{type(exc).__name__}: {exc}"
                print(f"[router] {name} failed to load, its families go to the next owner: {exc}", flush=True)
        gpu = ""
        try:
            import torch
            if torch.cuda.is_available():
                gpu = f", GPU peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
        except Exception:
            pass
        self.load_s = time.time() - t0
        print(f"[router] loaded in {self.load_s:.1f}s{gpu}; routes {self.routes}; delegates "
              f"{['rc_v1'] + list(self.delegates)}", flush=True)

    def _load_delegate(self, name: str, root: str) -> SafetyFilter:
        if name == "tika_v3":
            v3 = load_tika_v3(self.rc.perc.parts, os.path.join(root, "rc_v1", "part_seg.pt"))

            def sync(pol, q_cmd):
                pol.q_target = q_cmd

            def state_of(pol):
                return "hold" if pol.state == "HOLD" else f"tika_v3:{pol.state}"

            return SafetyFilter(v3, self.rc.kin, sync=sync, state_of=state_of)
        if name == "ring_act":
            from .ring_act.astra_act_ring.instruction import is_ring
            return SafetyFilter(load_ring_act(root), self.rc.kin, accepts=is_ring)
        if name in ("stack_goal", "lean_stack"):
            pol = load_stack_goal(root) if name == "stack_goal" else load_lean_stack(root)

            def accepts(instruction):
                g = parse_goals(instruction)
                return (len(g) == 2 and g[0]["shape"] == "washer" and g[0].get("seat") == "hole"
                        and g[1]["shape"] == "bolt" and g[1].get("on") == "washer")

            def state_of(p):
                st = next(reversed(p.episodes.values()), None) if p.episodes else None
                return getattr(st, "phase", "stack_goal")

            return SafetyFilter(pol, self.rc.kin, state_of=state_of, accepts=accepts)
        if name == "stack_act":
            pol = load_stack_act(root)

            def accepts(instruction):
                g = [x for x in parse_goals(instruction)]
                return (len(g) == 2 and g[0]["shape"] == "washer" and g[0].get("seat") == "hole"
                        and g[1]["shape"] == "bolt" and g[1].get("on") == "washer"
                        and g[0].get("seat_mm") in (24, 30) and g[0].get("seat_mm") == g[1].get("seat_mm"))

            def state_of(p):
                st = next(reversed(p.episodes.values()), None) if p.episodes else None
                return getattr(st, "phase", "stack_act")

            return SafetyFilter(pol, self.rc.kin, state_of=state_of, accepts=accepts)
        if name == "posefit":
            pol = load_posefit(root)

            def state_of(p):
                stage = getattr(p._ctrl, "stage", None) if p._ctrl is not None else None
                return "hold" if stage == "done" else f"posefit:{stage or p._phase}"

            return PassThrough(pol, state_of=state_of)
        if name == "rc148":
            from .rc148.policy import NataliePolicyV1 as Policy148
            pol = Policy148()
            pol.load()      # RC_WEIGHTS_DIR/rc_v1, as #148 loaded it

            def state_of(p):
                st = next(reversed(p.episodes.values()), None) if p.episodes else None
                return getattr(st, "phase", "rc148")

            return PassThrough(pol, state_of=state_of)
        if name == "pocket_act":
            pol = load_pocket_act(root)
            from .pocket_act.astra_act_pocket.entry import m36

            def accepts(instruction):
                return any(m36(g) for g in parse_goals(instruction))

            def state_of(p):
                st = next(reversed(p.episodes.values()), None) if p.episodes else None
                return getattr(st, "phase", "pocket_act")

            return SafetyFilter(pol, self.rc.kin, state_of=state_of, accepts=accepts)
        raise KeyError(f"unknown delegate {name}")

    def owner(self, instruction: str) -> tuple[str, str]:
        """(family, owner) for an instruction: the family's first owner that loaded and accepts it."""
        fam = family(instruction)
        for name in self.routes.get(fam, ("rc_v1",)):
            if name == "rc_v1":
                return fam, "rc_v1"
            d = self.delegates.get(name)
            if d is None:
                continue
            try:      # a specialist only on positive evidence in the words; anything unclear is rc_v1's
                if specialist_evidence(name, instruction) is None and (d.accepts is None or d.accepts(instruction)):
                    return fam, name
            except Exception:
                continue
        return fam, "rc_v1"

    def _pictures_agree(self, obs: dict, q: np.ndarray, parsed: list[dict]) -> tuple[bool | None, str]:
        """rc_v1's goal reader on the step-0 pictures against the parsed goals: (True, what) they show the
        same task, (False, what) they show another, (None, why) nothing was read. Nothing is kept: rc_v1, if
        it gets the episode, reads them again itself from a fresh state."""
        if not (PICTURE_VETO and rc_policy.GOAL_IMAGES):
            return None, "not checked"
        scratch = EpisodeState()
        self.rc._deadline = time.monotonic() + self.rc.ACT_SOFT_BUDGET_S
        views, cams = self.rc._look_cameras(scratch, obs, q)
        now = {k: np.ascontiguousarray(v[..., ::-1]) for k, v in views.items()}
        goal = {k: np.ascontiguousarray(decode_jpeg(v)[..., ::-1]) for k, v in obs["goal"].items()}
        reading = gr.read_goals(now, goal, cams, scratch.fixture, order_hint=parsed)
        if not reading:
            return None, "no goal read"
        ordered = any(g.get("ordered") for g in parsed) or any(g.seat_class == "bolt_through_washer" for g in reading)
        left = [g.as_parser_goal(ordered) for g in reading]
        for word in parsed:
            match = next((p for p in left if rc_policy._fits(word, p)), None)
            if match is None:
                return False, gr.describe(reading)
            left.remove(match)
        return (not left), gr.describe(reading)

    def _decline(self, name: str, obs: dict) -> tuple[str | None, str]:
        """(why the specialist must not take this episode or None, a note). Called at the episode's first
        request, before the specialist: nothing has moved, so rc_v1 can start cleanly from this same step."""
        text = str(obs.get("instruction", ""))
        if int(obs.get("step", 0)) != 0:
            return "the first request is not step 0", ""
        q = np.asarray(obs["proprio"]["joint_pos"], float)
        if q.shape != (6,) or float(np.max(np.abs(q - HOME_Q))) > HOME_TOL:
            return "the arm is not at home", ""
        images, goal = obs.get("images") or {}, obs.get("goal") or {}
        if any(v not in images or v not in goal for v in VIEWS):
            return "a camera or goal view is missing", ""
        parsed = [g for g in parse_goals(text) if supported(g)]
        d = self.delegates[name]
        if name == "ring_act":
            from .ring_act.astra_act_ring.instruction import is_ring
            if not is_ring(text):
                return "its is_ring() says not a ring instruction", ""
        elif hasattr(d.delegate, "_stack_size"):     # lean_stack / stack_goal / stack_act: their own goal check
            if len(parsed) != 2:
                return "not two supported goals", ""
            size = d.delegate._stack_size([dict(g) for g in parsed], obs)
            if size not in (24, 30):
                return f"its bore check gives {size}, not 24 or 30", ""
        agree, what = self._pictures_agree(obs, q, parsed)
        if agree is False:
            return f"the goal pictures show another task: {what}", ""
        return None, (f"goal pictures agree: {what}" if agree else f"goal pictures: {what}")

    def _to_rc(self, ep_id: str, obs: dict, notes: list[str], q_cmd: np.ndarray | None) -> dict:
        """rc_v1 takes the episode from this step with a fresh state (it plans and reads the goal pictures as at
        a first step: the caller makes sure the arm is at home), keeping the notes so far."""
        rc_st = EpisodeState()
        if q_cmd is not None:
            rc_st.q_cmd = np.asarray(q_cmd, float).copy()
        rc_st.notes.extend(notes)
        self.rc.episodes[ep_id] = rc_st
        self.episodes[ep_id] = rc_st
        return self.rc.act(obs)

    def _return_home(self, st: FilteredEpisode, ep_id: str, obs: dict) -> dict:
        """After a specialist failed with the arm away from home: open, lift, go to the home look pose through
        rc_v1's Mover (same speed and box safety), then hand the episode to rc_v1."""
        q = np.asarray(obs["proprio"]["joint_pos"], float)
        opening = float(obs["proprio"]["gripper"])
        if st.returning is None:
            kin = self.rc.kin
            kin.set_joints(q)
            here, rot = np.asarray(kin.grip_point(opening), float), np.asarray(kin.rotation(), float)
            up = np.array([here[0], here[1], max(float(here[2]), RETURN_LIFT_Z)])
            st.returning = Mover(kin)
            st.returning.load([Stage("open", here, rot, 1.0, 12, "count"),
                               Stage("lift", up, rot, 1.0, 120, "reached"),
                               Stage("home", self.rc.home_point, self.rc.home_rot, 1.0, 260, "reached")])
            st.phase = "return-home"
        a = st.returning.action(q, opening, st.q_cmd)
        if a is None:
            st.errors.append(f"step {int(obs.get('step', 0))}: back at home "
                             f"({float(np.max(np.abs(q - HOME_Q))):.3f} rad off), rc_v1 plans")
            return self._to_rc(ep_id, obs, st.notes, st.q_cmd)
        action = self.rc._out(a)
        st.q_cmd = st.q_cmd + np.clip(np.asarray(action["values"], float), -MAX_DELTA, MAX_DELTA)
        st.steps += 1
        return action

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        ep_id, step = str(obs.get("episode_id")), int(obs.get("step", 0))
        st = self.episodes.get(ep_id)
        if st is None:
            fam, owner = self.owner(str(obs.get("instruction", "")))
            note = ""
            if owner not in ("rc_v1", "rc148"):     # rc148 is a whole policy like rc_v1: no precondition
                try:
                    why, note = self._decline(owner, obs)
                except Exception as exc:      # the check itself failed: unclear, so rc_v1
                    why = f"precondition check failed ({type(exc).__name__}: {exc})"
                if why is not None:
                    self.route_notes[ep_id] = f"route: {fam} -> {owner} declined ({why}) -> rc_v1"
                    print(f"[router] {self.route_notes[ep_id]}", flush=True)
                    if len(self.route_notes) > 8:
                        self.route_notes.pop(next(iter(self.route_notes)))
                    owner = "rc_v1"
            if owner != "rc_v1":
                st = FilteredEpisode(owner, fam, Mover(self.rc.kin))
                if note:
                    st.errors.append(note)
            else:
                st = "rc_v1"
            self.episodes[ep_id] = st
            if len(self.episodes) > 8:
                self.episodes.pop(next(iter(self.episodes)))
        if isinstance(st, FilteredEpisode):
            if step in st.cache:
                return st.cache[step]
            if st.returning is not None:
                try:
                    action = self._return_home(st, ep_id, obs)
                except Exception as exc:      # the way home failed: rc_v1 from where the arm is
                    st.errors.append(f"step {step}: return home failed ({type(exc).__name__}: {exc}), rc_v1 plans here")
                    return self._to_rc(ep_id, obs, st.notes, st.q_cmd)
            else:
                try:
                    action = self.delegates[st.owner].act(st, obs)
                except Exception as exc:
                    # The specialist failed. Nothing sent yet: rc_v1 starts from this same step, the arm at home.
                    # After it has moved: back to the home look pose first (rc_v1 reads the goal pictures there).
                    moved = st.steps > 0 or float(np.max(np.abs(
                        np.asarray(obs["proprio"]["joint_pos"], float) - HOME_Q))) > HOME_TOL
                    st.errors.append(f"step {step}: route: {st.owner} failed ({type(exc).__name__}: {exc}) -> rc_v1"
                                     + (" after returning home" if moved else ""))
                    print(f"[router] {st.errors[-1]}", flush=True)
                    if not moved:
                        return self._to_rc(ep_id, obs, st.notes, st.q_cmd)
                    st.queue.clear()
                    try:
                        action = self._return_home(st, ep_id, obs)
                    except Exception as exc2:  # the way home failed: rc_v1 from where the arm is
                        st.errors.append(f"step {step}: return home failed ({type(exc2).__name__}: {exc2}), rc_v1 plans here")
                        return self._to_rc(ep_id, obs, st.notes, st.q_cmd)
            if not isinstance(self.episodes.get(ep_id), FilteredEpisode):
                return action      # rc_v1 took over on this step and keeps its own cache from here
            st.cache[step] = action
            if len(st.cache) > 64:
                st.cache.pop(min(st.cache))
            return action
        action = self.rc.act(obs)
        rc_st = self.rc.episodes.get(ep_id)
        if rc_st is not None and self.episodes.get(ep_id) == "rc_v1":
            self.episodes[ep_id] = rc_st   # the evaluation tools read phase/notes/mover from here
            rc_st.notes.insert(0, self.route_notes.pop(ep_id, None)
                               or f"route: {family(str(obs.get('instruction', '')))} -> rc_v1")
        return action
