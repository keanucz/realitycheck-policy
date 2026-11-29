"""Router: one submission, several camera-only policies. Each episode goes, whole, to the policy that is better
at its task family, decided from the instruction text only (rc_v1's parse_goals; never the task id).

  family  instruction (parse_goals)                                         owners (ROUTES, measured below)
  ring    one goal: a washer onto / around a bolt (on == "bolt")            ring_act
  stand   one goal: a bolt standing on its head in the tray                 rc_v1
  stack   a washer over a bore, then a bolt through it                      lean_stack
  m36     any goal puts an M36 nut in its pocket (pocket_36, pair_*_36)     rc_v1 (pocket_act ready)
  pair    a bolt into its bore and a nut into its pocket, both named by size  rc_v1
  tray    every goal is a part into the tray (no pose, no stack)            rc_v1
  fixture a bolt into its bore and a nut into its pocket named by rule (the public fixture task)  rc_v1
  bore    one goal: a bolt into its bore                                    rc_v1
  pocket  one goal: a nut (M24/M30) into its pocket                         rc_v1
  other   ambiguous or empty                                                rc_v1

ROUTES is the table: each family lists owners in order of preference, and the first one that loaded and
accepts the instruction gets the episode (rc_v1 always accepts). Delegates (a delegate that fails to load is
skipped, its families fall to the next owner):
  tika_v3     VisionIKPolicyV3, policy/tika_v3 (tikadevin/modal-vla-ik @cc68846)
  ring_act    jooncodex's ring ACT, policy/ring_act (c3d42e5); takes only what its own is_ring() accepts
  pocket_act  jooncodex's M36 pocket specialist, policy/pocket_act (661671d); takes only M36-nut goals
  stack_act   jooncodex's washer-then-bolt stack specialist, policy/stack_act (stack-83e402b)
  stack_goal  its goal-view successor, policy/stack_goal (goal-stack-f215cd0)
  lean_stack  its successor with leaning-bolt face scan, policy/lean_stack (lean-stack-da1ca2d)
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

Runtime guard (natalie/router-robust-runtime). Once routed, a specialist keeps the episode only while it acts:
  watchdog  progress is the arm moving (measured joints), the hand moving (measured opening or the commanded
            grip) or the specialist's own phase/stage changing while the safety box is not holding the arm.
            WATCH[family]: no progress for `stall` steps, a specialist that says it has finished ("hold") while
            the episode goes on (the engine ends an episode 6 steps after success) for `finished` steps, or
            the episode reaching step `budget` (rc_v1 still needs its own steps), hands the episode back:
            open, lift, home, then rc_v1 from a fresh state (as a specialist failure does).
  answers   every answer is checked (six finite values, a finite grip, a chunk of 1 to 16): a malformed
            answer, a call slower than SLOW_CALL_S, or more than DELEGATE_TOTAL_S of specialist time in the
            episode is a specialist failure. With CALL_TIMEOUT_S a specialist call runs in a worker thread
            and a call that does not return in time is abandoned (that specialist takes no new episode
            while its call is still running).
  output    whatever happens inside, act() returns a valid action (a hold at the last grip on any error) and
            a hand-over that would put a second heavy step (rc_v1's plan) into an already slow call holds
            one step instead, so no call stacks two perception passes.
  measured  (Modal L40S, judged safety, 0 protective stops in every run below)
            ring_act forced, off the pads (design_ring, 24 eval starts): 0/24 0.01 -> 19/24 64.52 (rc_v1 alone
            21/24 76.55, so ring stays rc_v1's); on the pads (design_ring_matrix, 20): 18/20 81.81 -> 19/20 85.72,
            all 18 ring_act successes kept at the same steps; lean_stack stack_24/30 0:8 eval: base tree 2/16
            12.00, this 2/16 11.99 (same steps on 15/16; the 16th handed over by the slow-call rule, same score),
            public 12/16 57.35 with no hand-over; worst call 1.4 s (step 0's routing checks), hand-overs less.
            Fault injection: tests/test_router_runtime.py (base router 10/20 cases failed, this 22/22).
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import queue
import re
import threading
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
# Specialists routed on the words alone, as in #159 (judged hidden 1: 77.92): no positive-evidence check and no
# step-0 decline. On the judge-like stack starts the decline sent jl_stack_06 (goal reader saw only the bolt)
# and jl_stack_12 (parser kept one of the two goals) to rc_v1, which failed both (75.0 -> 2.1, 73.0 -> 7.5).
# A specialist that raises or answers with no usable action still hands over to rc_v1.
WORDS_ONLY = frozenset(("lean_stack",))
# lean_stack's survey registers the fixture from the cyan silhouette in the exact wrist camera (survey_register)
# instead of its learned bore model, which extrapolates past its public-profile training poses (+-4 cm / +-15 deg).
STACK_REGISTER = os.environ.get("RC_STACK_REGISTER", "1") == "1"

LEAN_STACK_PLAN = os.environ.get("RC_LEAN_STACK_PLAN", "1") == "1"   # lean_stack's wrist-survey washer plan (see load_lean_stack)
# Runtime guard (see the module docstring). RC_ROUTER_WATCHDOG=0 turns the watchdog off (answers and output
# checks stay on). Steps per family: rc_v1's successes take 132-196 steps on ring (domain sweep, 22 starts) plus
# about 100 to come home; ring_act's own successes end by step 228 (18/18 on the matrix pads), lean_stack's by
# 688 (9/30 sweep), so stack gets no budget: rc_v1 could not finish a stack after lean_stack's latest success.
WATCHDOG = os.environ.get("RC_ROUTER_WATCHDOG", "1") == "1"
Q_MOVE = 0.02          # rad: measured joint motion (max over joints, from the last progress) that is progress
OPEN_MOVE = 0.05       # measured gripper opening change that is progress
WATCH = {"ring": {"stall": 50, "finished": 30, "budget": 500},
         "stack": {"stall": 150, "finished": 0, "budget": 0}}
WATCH_DEFAULT = {"stall": 150, "finished": 0, "budget": 0}
for _item in os.environ.get("RC_ROUTER_WATCH", "").split(","):     # "ring=50/30/500,stack=150/30/0" (testing)
    if "=" in _item:
        _fam, _vals = _item.split("=", 1)
        try:
            _s, _f, _b = (int(v) for v in _vals.split("/"))
            WATCH[_fam.strip()] = {"stall": _s, "finished": _f, "budget": _b}
        except ValueError:
            pass
SLOW_CALL_S = float(os.environ.get("RC_ROUTER_SLOW_CALL_S", "4.0"))        # one specialist call slower than this
# (lean_stack: 0.5-1.6 s per call at worst, once 2.2 s, on 16 eval stack starts; ring_act 0.2 s)
DELEGATE_TOTAL_S = float(os.environ.get("RC_ROUTER_DELEGATE_TOTAL_S", "40"))  # specialist seconds per episode
CALL_TIMEOUT_S = float(os.environ.get("RC_ROUTER_CALL_TIMEOUT_S", "6.0"))    # 0: specialist calls run inline
DEFER_S = float(os.environ.get("RC_ROUTER_DEFER_S", "0.35"))   # a call already this slow does not also start rc_v1
MAX_CHUNK = 16
MAX_INSTRUCTION = 2000   # characters of the instruction the router and its policies are given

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
ROUTES = {"ring": ("rc_v1",), "stand": ("rc_v1",), "stack": ("lean_stack",), "tray": ("rc_v1",),
          "m36": ("rc_v1",), "pair": ("rc_v1",), "fixture": ("rc_v1",), "bore": ("rc_v1",), "pocket": ("rc_v1",),
          "other": ("rc_v1",)}
# Families family() can return. "fixture", "bore" and "pocket" were one "other" row before (same owner, rc_v1):
# split so a per-task specialist can get its own row; "other" is now only what fits no family (ambiguous, empty).
# A row can also be keyed by task_key() ("pair_24_36_nb", "bore_16", "stack_30"): that row wins over its family's.
FINE_FAMILIES = ("ring", "stand", "stack", "m36", "pair", "tray", "fixture", "bore", "pocket", "other")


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
    """The task family a list of parser goals describes (see FINE_FAMILIES)."""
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
                    for g in goals)):
        if all(g.get("size_mm") and not g.get("size") and not g.get("near") for g in goals):
            return "pair"     # a bolt and a nut both named by size ("the M16 bolt ... the M30 nut")
        return "fixture"      # the public fixture task names them by rule ("the smaller bolt", "the nut")
    if all(g.get("seat") == "tray" and not g.get("pose") and not g.get("on") for g in goals):
        return "tray"
    if len(goals) == 1 and not goals[0].get("on") and not goals[0].get("pose"):
        g = goals[0]
        if g["shape"] == "bolt" and g.get("seat") == "hole":
            return "bore"
        if g["shape"] == "nut" and g.get("seat") == "pocket":
            return "pocket"
    return "other"


def task_key(goals: list[dict]) -> str:
    """A finer label than the family, for per-task rows and logs: the family plus the sizes the words name and,
    for a pair, the order ("pair_16_24_nb": nut first; "_bn": bolt first; "_any": no order)."""
    fam = family_of(goals)

    def size(g):
        return g.get("size_mm") or g.get("seat_mm") or g.get("on_mm")

    if fam in ("pair", "m36") and len(goals) == 2 and {g["shape"] for g in goals} == {"bolt", "nut"}:
        bolt = next(g for g in goals if g["shape"] == "bolt")
        nut = next(g for g in goals if g["shape"] == "nut")
        order = "any" if not any(g.get("ordered") for g in goals) else ("bn" if goals[0] is bolt else "nb")
        return f"pair_{size(bolt) or 'x'}_{size(nut) or 'x'}_{order}"
    if fam in ("stack", "ring", "stand", "bore", "pocket", "m36") and goals:
        g = goals[-1] if fam == "stack" else goals[0]
        s = (g.get("on_mm") if fam == "ring" else size(g)) or goals[0].get("seat_mm")
        fam = "pocket" if fam == "m36" else fam     # one goal: the M36 nut alone (pocket_36)
        return f"{fam}_{s}" if s else fam
    return fam


def routes() -> dict[str, tuple[str, ...]]:
    """ROUTES, with RC_ROUTER_TABLE="ring=ring_act>tika_v3,stack=tika_v3" rows on top (testing only)."""
    table = dict(ROUTES)
    for item in os.environ.get("RC_ROUTER_TABLE", "").split(","):
        if "=" in item:
            fam, owners = (s.strip() for s in item.split("=", 1))
            if owners and (fam in table or fam.split("_")[0] in table):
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

    from .lean_stack.survey_register import SurveyRegistration, bores

    class RouterLeanStack(LeanStackPolicy):
        def act(self, obs):
            # CombinedPolicy.act without its is_ring() branch: the router sends lean_stack stack instructions only,
            # and its ring policy is not loaded here (pol.ring is None), so a stack wording that is_ring() also
            # matches ("...the washer over the M30 opening, then place the bolt through its centre") would crash
            # into rc_v1 instead of running the stack plan.
            with self.action_lock:
                action = NataliePolicyV1.act(self, obs)
                st = self.episodes[str(obs["episode_id"])]
                first_hold = getattr(st, "first_terminal_hold", None)
                if first_hold is not None and obs["step"] >= first_hold:
                    return {"type": "action_chunk", "actions": [action] * 16}
                return action

        def _stack_size(self, goals, obs):
            # RC_LEAN_STACK_PLAN=0 (measurement switch, default on): no wrist-survey washer plan; the episode runs
            # the bundle's own rc_v1 path (goal pictures, its large-bolt hidden_stack), as an unparsed wording did.
            if not LEAN_STACK_PLAN:
                return None
            return super()._stack_size(goals, obs)

        def _act(self, st, obs):
            saved = rc_policy.hk
            rc_policy.hk = stack_hk
            try:
                return super()._act(st, obs)
            finally:
                rc_policy.hk = saved
                if not getattr(st, "lean_plan_noted", False) and str(getattr(st, "phase", "")).startswith("stack-"):
                    st.lean_plan_noted = True       # which inner plan ran, for the evaluation tools
                    st.notes.append("lean_stack: wrist-survey washer plan")

        def _observe_stack(self, st, image, q):
            """LeanStackPolicy's survey look, with the fixture registered from the cyan silhouette in the exact
            wrist camera (survey_register) instead of the learned bore regression, when STACK_REGISTER is on
            and the silhouette fits. The washer template match and the leaning-bolt face scan are Joon's,
            the face scan now on the registered fixture."""
            if not STACK_REGISTER:
                return super()._observe_stack(st, image, q)
            pose = self.survey_reg.fixture(image, q)
            if pose is None:
                st.notes.append(f"stack survey: registration declined {self.survey_reg.last}; bore model kept")
                return super()._observe_stack(st, image, q)
            size = st.goals[0]["seat_mm"]
            k = (24, 30).index(size)
            st.fixture = pose
            washer = self.stack_vision.washer_position(image, q)
            seat = np.r_[bores(pose)[k], 0.115]
            x, heads, tips, _ = self.face_scan.candidates(image, q, st.fixture, size)
            scores = x @ self.face_coef[k]
            best = int(np.argmax(scores))
            if scores[best] > 0.65:
                st.goals[1]["face_estimate"] = heads[best], tips[best], float(scores[best])
            st.notes.append(f"stack survey: fixture registered {self.survey_reg.last}")
            return washer, seat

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
    pol.survey_reg = SurveyRegistration(pol.kin, pol.fixture_refiner)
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


def usable_actions(out) -> list[dict]:
    """The joint_delta steps in a delegate's answer. Raises ValueError when the answer is no usable action
    (not a joint_delta or a non-empty action_chunk of them, wrong length, not finite): the router then hands
    the episode to rc_v1 instead of sending holds for a specialist that is not acting."""
    if not isinstance(out, dict) or out.get("type") not in ("joint_delta", "action_chunk"):
        raise ValueError(f"no usable action ({type(out).__name__} {out.get('type') if isinstance(out, dict) else ''})")
    acts = out.get("actions") if out["type"] == "action_chunk" else [out]
    if not isinstance(acts, (list, tuple)) or not acts:
        raise ValueError("no usable action (empty chunk)")
    if len(acts) > MAX_CHUNK:
        raise ValueError(f"no usable action (a chunk of {len(acts)}, more than {MAX_CHUNK})")
    for a in acts:
        try:
            values = np.asarray(a.get("values", ()) if isinstance(a, dict) else (), float)
            grip = float(a.get("gripper", 1.0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"no usable action (not numbers: {exc})") from None
        if values.shape != (6,) or not np.all(np.isfinite(values)) or not np.isfinite(grip):
            raise ValueError("no usable action (values not six finite numbers)")
    return list(acts)


def valid_action(action) -> dict | None:
    """The action rebuilt with only the fields the runner accepts, or None when it is not a valid action
    (six finite joint deltas and a finite grip in [0, 1], or a chunk of 1 to 16 of them)."""
    def one(a):
        if not isinstance(a, dict) or a.get("type", "joint_delta") != "joint_delta":
            return None
        try:
            values = [float(v) for v in a["values"]]
            grip = float(a.get("gripper", 1.0))
        except (KeyError, TypeError, ValueError):
            return None
        if len(values) != 6 or not all(np.isfinite(values)) or not np.isfinite(grip):
            return None
        return {"type": "joint_delta", "values": [float(np.clip(v, -MAX_DELTA, MAX_DELTA)) for v in values],
                "gripper": float(np.clip(grip, 0.0, 1.0))}
    if isinstance(action, dict) and action.get("type") == "action_chunk":
        acts = action.get("actions")
        if not isinstance(acts, (list, tuple)) or not 1 <= len(acts) <= MAX_CHUNK:
            return None
        out = [one(a) for a in acts]
        return None if any(a is None for a in out) else {"type": "action_chunk", "actions": out}
    return one(action)


def hold_action(grip: float = 1.0) -> dict:
    return {"type": "joint_delta", "values": [0.0] * 6, "gripper": float(np.clip(grip, 0.0, 1.0))}


class _Caller:
    """Runs one specialist's act() in its own worker thread with a timeout, so a call that hangs cannot take
    the episode past the runner's per-call limit: the router abandons it (the thread finishes on its own) and
    the specialist takes no new episode until it has."""

    def __init__(self):
        # One persistent daemon thread (the same thread for every call, so thread-local state is stable; a
        # daemon, so an abandoned call can never hold the process open at exit).
        self.jobs: queue.SimpleQueue = queue.SimpleQueue()
        self.pending: cf.Future | None = None
        threading.Thread(target=self._loop, name="router-delegate", daemon=True).start()

    def _loop(self):
        while True:
            fn, arg, fut = self.jobs.get()
            if fut.set_running_or_notify_cancel():
                try:
                    fut.set_result(fn(arg))
                except BaseException as exc:  # noqa: BLE001 - handed to the caller
                    fut.set_exception(exc)

    @property
    def busy(self) -> bool:
        return self.pending is not None and not self.pending.done()

    def call(self, fn, obs, timeout: float):
        if self.busy:
            raise TimeoutError("an earlier call is still running")
        fut: cf.Future = cf.Future()
        self.jobs.put((fn, obs, fut))
        try:
            return fut.result(timeout=timeout)
        except cf.TimeoutError:
            self.pending = fut
            raise TimeoutError(f"no answer within {timeout:.1f}s") from None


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
        # watchdog: the last progress (step, measured joints and opening, commanded grip, phase, box holds)
        self.prog: dict | None = None
        self.finished_step: int | None = None
        self.delegate_s = 0.0           # seconds spent in the specialist's act() this episode
        self.max_call_s = 0.0
        self.handed: str | None = None  # why the episode left the specialist

    @property
    def notes(self) -> list[str]:
        return [f"route: {self.family} -> {self.owner}",
                f"filter: {self.steps} steps, {self.calls} delegate calls, {self.scaled} shortened, "
                f"{self.j_clip} J1/J3-clipped, {self.mover.box_holds} box holds, {self.catchup_steps} catch-up, "
                f"max wanted lead speed {self.max_lead_speed:.2f} m/s, specialist {self.delegate_s:.1f}s "
                f"(max call {self.max_call_s:.2f}s)"] + self.errors


def watchdog(st: FilteredEpisode, step: int, q: np.ndarray, opening: float, cfg: dict) -> str | None:
    """Why the specialist must hand this episode back now (None: it keeps it). Called once per step, before the
    specialist is asked; progress is updated from the measured arm and the specialist's last reported phase."""
    box = st.mover.box_holds
    if st.prog is None:
        st.prog = {"step": step, "q": q.copy(), "open": opening, "grip": st.grip, "phase": st.phase, "box": box}
        return None
    p = st.prog
    moved = (float(np.max(np.abs(q - p["q"]))) > Q_MOVE or abs(opening - p["open"]) > OPEN_MOVE
             or abs(st.grip - p["grip"]) > 0.5)
    # A new phase is progress only while the box is not holding the arm (a specialist whose own command runs
    # on through its waypoints while the arm stands at the box edge is not making progress).
    phased = st.phase != p["phase"] and box == p["box"]
    if moved or phased:
        st.prog = {"step": step, "q": q.copy(), "open": opening, "grip": st.grip, "phase": st.phase, "box": box}
    else:
        p["phase"], p["box"] = st.phase, box
    if st.phase == "hold":
        st.finished_step = step if st.finished_step is None else st.finished_step
        if cfg.get("finished") and step - st.finished_step >= cfg["finished"]:
            return f"finished {step - st.finished_step} steps ago without the episode ending"
        return None       # a finished specialist is judged by the `finished` rule only
    st.finished_step = None
    if cfg.get("stall") and step - st.prog["step"] >= cfg["stall"]:
        return f"no progress for {step - st.prog['step']} steps (phase {st.phase})"
    if cfg.get("budget") and step >= cfg["budget"]:
        return f"step budget {cfg['budget']} reached (phase {st.phase})"
    return None


class SafetyFilter:
    """Wraps a delegate policy whose own speed limiting assumes the arm follows its command."""

    def __init__(self, delegate, kin, sync: Callable[[Any, np.ndarray], None] | None = None,
                 state_of: Callable[[Any], str] | None = None, accepts: Callable[[str], bool] | None = None):
        self.delegate, self.kin = delegate, kin
        self.sync = sync            # tell the delegate where the command really is before it plans
        self.state_of = state_of    # the delegate's own phase name, "hold" when it has finished
        self.accepts = accepts      # instruction -> whether this delegate takes it (None: every routed one)
        self.raw = False            # diagnosis only (RC_ROUTER_RAW): pass the delegate's deltas through unfiltered
        self.caller = _Caller() if CALL_TIMEOUT_S > 0 else None

    @property
    def busy(self) -> bool:
        """An abandoned call of this specialist is still running: it takes no new episode."""
        return self.caller is not None and self.caller.busy

    def _ask(self, st: FilteredEpisode, obs: dict):
        t0 = time.monotonic()
        try:
            if self.caller is not None:
                return self.caller.call(self.delegate.act, obs, CALL_TIMEOUT_S)
            return self.delegate.act(obs)
        finally:
            dt = time.monotonic() - t0
            st.delegate_s += dt
            st.max_call_s = max(st.max_call_s, dt)
            if dt > SLOW_CALL_S:
                raise TimeoutError(f"a call took {dt:.1f}s (over {SLOW_CALL_S:.1f}s)")
            if st.delegate_s > DELEGATE_TOTAL_S:
                raise TimeoutError(f"{st.delegate_s:.0f}s of specialist time this episode (over {DELEGATE_TOTAL_S:.0f}s)")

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
            out = self._ask(st, obs)
            st.calls += 1
            # Every answer must be a usable action (six finite values, a finite grip, 1 to 16 of them): anything
            # else is a specialist failure (the router hands the episode to rc_v1), never a NaN sent on.
            acts = usable_actions(out)
            # Without sync the delegate keeps its own idea of the command: follow that trajectory, so a step
            # the filter shortened is made up on the next ones instead of leaving a permanent offset.
            target = st.q_intent.copy()
            for a in acts:
                target = target + np.clip(np.asarray(a.get("values", [0.0] * 6), float), -MAX_DELTA, MAX_DELTA)
                st.queue.append((target.copy(), float(np.clip(a.get("gripper", st.grip), 0.0, 1.0))))
            st.q_intent = target
            if self.state_of is not None:
                try:
                    st.phase = str(self.state_of(self.delegate))
                except Exception as exc:   # a phase we cannot read is no phase change, never a failure
                    st.phase = f"{st.owner}:state unreadable ({type(exc).__name__})"
        if st.phase == "hold" and float(np.max(np.abs(st.q_intent - st.q_cmd))) <= 1e-6:
            # The delegate has finished and the command has caught up: one 16-step hold chunk per /act, not one
            # step (a finished lean_stack episode made ~1150 single-step calls; #187's policy_timeout was a connect
            # timeout on the HTTP/1.0, listen(5) runtime: keanudevin TIMEOUT_AUDIT.md).
            st.queue.clear()
            st.steps += 16
            hold = {"type": "joint_delta", "values": [0.0] * 6, "gripper": float(st.grip)}
            return {"type": "action_chunk", "actions": [dict(hold) for _ in range(16)]}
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


def _episode_phase(pol, default: str) -> str:
    """The phase of a NataliePolicyV1-style delegate's latest episode, with its Mover stage ("place:3/7") so the
    watchdog sees each finished stage of a long plan as progress; "hold" (finished) stays "hold"."""
    st = next(reversed(pol.episodes.values()), None) if getattr(pol, "episodes", None) else None
    phase = getattr(st, "phase", default)
    mover = getattr(st, "mover", None)
    if phase == "hold" or mover is None:
        return phase
    return f"{phase}:{mover.i}/{len(mover.stages)}"


# ---------------------------------------------------------------------------------------------------- time guard
# natalie/timeout-guard. The judged runner gives a repetition 90 s of /act time, transport included, and caps each
# call by what remains (contestants/RULES.md "Limits", docs/api.md "/act budget arithmetic"); a call past the
# remainder is a policy_timeout. So: (1) no call waits on the policy for more than CALL_WAIT_S: the policy's
# step runs on a worker thread and, when it is not done in time, this call answers a zero-delta hold at the
# current grip while the work goes on (the next calls wait for it again; its answer is sent when it is ready,
# the arm having held still meanwhile); (2) a per-repetition governor estimates the runner's clock (time in
# act() plus TRANSPORT_S per call) and past CHEAP_AFTER_S gives rc_v1 a short soft budget for its optional
# fallback loops; past HOLD_AFTER_S it answers 16-step hold chunks only (scored on the state reached), so the
# estimate cannot reach 90 s. RC_TIME_GUARD=0 turns it off.
TIME_GUARD = os.environ.get("RC_TIME_GUARD", "1") == "1"
CALL_WAIT_S = float(os.environ.get("RC_CALL_WAIT_S", "1.0"))
TRANSPORT_S = float(os.environ.get("RC_TRANSPORT_S", "0.04"))   # per call: a team measured 23 ms p50
CHEAP_AFTER_S = float(os.environ.get("RC_CHEAP_AFTER_S", "60"))
HOLD_AFTER_S = float(os.environ.get("RC_HOLD_AFTER_S", "75"))
CHEAP_SOFT_BUDGET_S = 0.3
STUCK_S = float(os.environ.get("RC_STUCK_S", "5.0"))   # a policy step running this long is waited on only briefly


class _Worker:
    """One persistent daemon thread that runs the policy's steps (a daemon: it never holds the process open)."""

    def __init__(self):
        import concurrent.futures as cf
        import queue
        import threading
        self._cf = cf
        self.jobs = queue.SimpleQueue()
        threading.Thread(target=self._loop, name="rc-time-guard", daemon=True).start()

    def _loop(self):
        while True:
            fn, arg, fut = self.jobs.get()
            if fut.set_running_or_notify_cancel():
                try:
                    fut.set_result(fn(arg))
                except BaseException as exc:  # noqa: BLE001 - handed to the caller
                    fut.set_exception(exc)

    def submit(self, fn, arg):
        fut = self._cf.Future()
        self.jobs.put((fn, arg, fut))
        return fut


class _Clock:
    """One repetition's time as the runner counts it (estimated), and the step being worked on."""

    def __init__(self):
        self.spent, self.calls, self.held = 0.0, 0, 0
        self.pending = None          # (future, step) of a policy step still running
        self.grip = 1.0              # the last gripper target sent
        self.mode = "normal"
        self.max_call = 0.0

    @property
    def estimate(self) -> float:
        return self.spent + self.calls * TRANSPORT_S


def _hold(grip: float, n: int = 1) -> dict:
    one = {"type": "joint_delta", "values": [0.0] * 6, "gripper": float(np.clip(grip, 0.0, 1.0))}
    return one if n == 1 else {"type": "action_chunk", "actions": [dict(one) for _ in range(n)]}


def _last_grip(action, default: float) -> float:
    try:
        a = action["actions"][-1] if action.get("type") == "action_chunk" else action
        g = float(a["gripper"])
        return g if np.isfinite(g) else default
    except Exception:
        return default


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

            def state_of(pol):
                # RingACTPolicy keeps (controller, replies) per episode, the latest last: survey, then the eight
                # waypoints of its pick-and-release plan; past the last one it sends zeros ("hold").
                ctrl = next(reversed(pol.episodes.values()))[0] if pol.episodes else None
                motion = getattr(ctrl, "motion", None)
                if ctrl is None or not getattr(ctrl, "moving", False) or motion is None:
                    return "ring_act:survey"
                plan = getattr(motion, "plan", None) or []
                return "hold" if motion.i >= len(plan) else f"ring_act:waypoint {motion.i}"

            return SafetyFilter(load_ring_act(root), self.rc.kin, state_of=state_of, accepts=is_ring)
        if name in ("stack_goal", "lean_stack"):
            pol = load_stack_goal(root) if name == "stack_goal" else load_lean_stack(root)

            def accepts(instruction):
                g = parse_goals(instruction)
                return (len(g) == 2 and g[0]["shape"] == "washer" and g[0].get("seat") == "hole"
                        and g[1]["shape"] == "bolt" and g[1].get("on") == "washer")

            def state_of(p):
                return _episode_phase(p, "stack_goal")

            return SafetyFilter(pol, self.rc.kin, state_of=state_of, accepts=accepts)
        if name == "stack_act":
            pol = load_stack_act(root)

            def accepts(instruction):
                g = [x for x in parse_goals(instruction)]
                return (len(g) == 2 and g[0]["shape"] == "washer" and g[0].get("seat") == "hole"
                        and g[1]["shape"] == "bolt" and g[1].get("on") == "washer"
                        and g[0].get("seat_mm") in (24, 30) and g[0].get("seat_mm") == g[1].get("seat_mm"))

            def state_of(p):
                return _episode_phase(p, "stack_act")

            return SafetyFilter(pol, self.rc.kin, state_of=state_of, accepts=accepts)
        if name == "pocket_act":
            pol = load_pocket_act(root)
            from .pocket_act.astra_act_pocket.entry import m36

            def accepts(instruction):
                return any(m36(g) for g in parse_goals(instruction))

            def state_of(p):
                return _episode_phase(p, "pocket_act")

            return SafetyFilter(pol, self.rc.kin, state_of=state_of, accepts=accepts)
        raise KeyError(f"unknown delegate {name}")

    def owner(self, instruction: str) -> tuple[str, str]:
        """(family, owner) for an instruction: the first owner that loaded and accepts it, from the task_key() row
        when the table has one, else from the family's row."""
        try:
            goals = parse_goals(instruction or "")
        except Exception:
            goals = []
        fam = family_of(goals)
        for name in self.routes.get(task_key(goals), self.routes.get(fam, ("rc_v1",))):
            if name == "rc_v1":
                return fam, "rc_v1"
            d = self.delegates.get(name)
            if d is None:
                continue
            try:      # a specialist only on positive evidence in the words; anything unclear is rc_v1's
                if ((name in WORDS_ONLY or specialist_evidence(name, instruction) is None)
                        and (d.accepts is None or d.accepts(instruction))):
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
        # This call already spent DEFER_S (a specialist step, a picture check): hold this step and let rc_v1 plan
        # on the next call, so one call never carries two heavy passes.
        spent = time.monotonic() - getattr(self, "_t_call", time.monotonic())
        if spent > DEFER_S:
            step = int(obs.get("step", 0))
            rc_st.notes.append(f"step {step}: rc_v1 plans from the next call (this one already took {spent:.2f}s)")
            action = hold_action(getattr(self, "_last_grip", {}).get(ep_id, 1.0))
            rc_st.cache[step] = action
            return action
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

    def _hand_back(self, st: FilteredEpisode, ep_id: str, obs: dict, why: str) -> dict:
        """The specialist gives the episode up (it failed, or the watchdog says so). Nothing sent yet and the arm
        at home: rc_v1 starts from this same step. After it has moved: back to the home look pose first (rc_v1
        reads the goal pictures there), then rc_v1."""
        step = int(obs.get("step", 0))
        q = np.asarray(obs["proprio"]["joint_pos"], float)
        moved = st.steps > 0 or q.shape != (6,) or float(np.max(np.abs(q - HOME_Q))) > HOME_TOL
        st.handed = why
        st.errors.append(f"step {step}: route: {st.owner} {why} -> rc_v1" + (" after returning home" if moved else ""))
        print(f"[router] {st.errors[-1]}", flush=True)
        st.queue.clear()
        if not moved:
            return self._to_rc(ep_id, obs, st.notes, st.q_cmd)
        try:
            return self._return_home(st, ep_id, obs)
        except Exception as exc:  # the way home failed: rc_v1 from where the arm is
            st.errors.append(f"step {step}: return home failed ({type(exc).__name__}: {exc}), rc_v1 plans here")
            return self._to_rc(ep_id, obs, st.notes, st.q_cmd)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        """The time guard around _route_act (see "time guard" above): no call waits more than CALL_WAIT_S on the
        policy, and a repetition's estimated /act time never reaches the runner's 90 s."""
        if not TIME_GUARD:
            return self._route_act(obs)
        t0 = time.monotonic()
        if not hasattr(self, "_clocks"):
            self._clocks: dict[str, _Clock] = {}
            self._worker = _Worker()
            self._soft_budget = self.rc.ACT_SOFT_BUDGET_S
        try:
            ep, step_now = str(obs.get("episode_id")), int(obs.get("step", 0))
        except Exception:     # not an observation: the inner act answers it (a hold)
            return self._route_act(obs)
        clock = self._clocks.get(ep)
        if clock is None:
            clock = self._clocks[ep] = _Clock()
            while len(self._clocks) > 8:
                self._clocks.pop(next(iter(self._clocks)))
        try:
            if clock.estimate > HOLD_AFTER_S and clock.mode != "hold":
                clock.mode = "hold"
                self._note(ep, f"time guard: about {clock.estimate:.0f}s of /act time used, holding from step "
                               f"{obs.get('step')} (16-step hold chunks)")
            elif clock.estimate > CHEAP_AFTER_S and clock.mode == "normal":
                clock.mode = "cheap"
                self._note(ep, f"time guard: about {clock.estimate:.0f}s of /act time used at step {obs.get('step')}, "
                               f"short soft budget for optional perception from here")
            if clock.mode == "hold":
                action = _hold(clock.grip, 16)
            else:
                self.rc.ACT_SOFT_BUDGET_S = CHEAP_SOFT_BUDGET_S if clock.mode == "cheap" else self._soft_budget
                if clock.pending is None:
                    clock.pending = (self._worker.submit(self._route_act, obs), step_now)
                    clock.pending_since = time.monotonic()
                fut, asked = clock.pending
                # A step that has run for STUCK_S already is waited on only briefly: holds then cost the budget
                # almost nothing while it finishes (or never does).
                stuck = time.monotonic() - getattr(clock, "pending_since", t0) > STUCK_S
                wait = 0.02 if stuck else max(0.0, CALL_WAIT_S - (time.monotonic() - t0))
                try:
                    action = fut.result(timeout=wait)
                    clock.pending = None
                    if asked != step_now:
                        self._note(ep, f"time guard: step {asked}'s answer sent at step {obs.get('step')} "
                                       f"({clock.held} hold steps while it ran)", once=False)
                except self._worker._cf.TimeoutError:
                    action = _hold(clock.grip)          # still running: hold still, keep the grip
                    clock.held += 1
                except Exception as exc:                # _route_act raised (it should not): hold, ask again
                    clock.pending = None
                    self._note(ep, f"time guard: step {asked} raised {type(exc).__name__}: {exc}; holding")
                    action = _hold(clock.grip)
        except Exception as exc:  # the guard itself must never cost the call
            print(f"[router] time guard error {type(exc).__name__}: {exc}", flush=True)
            action = _hold(clock.grip)
        clock.grip = _last_grip(action, clock.grip)
        dt = time.monotonic() - t0
        clock.spent += dt
        clock.calls += 1
        clock.max_call = max(clock.max_call, dt)
        return action

    def _note(self, ep: str, text: str, once: bool = True) -> None:
        st = self.episodes.get(ep)
        notes = st.errors if isinstance(st, FilteredEpisode) else getattr(st, "notes", None)
        print(f"[router] {text}", flush=True)
        if isinstance(notes, list) and (not once or text not in notes) and len(notes) < 400:
            notes.append(text)

    def _route_act(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Never raises and always answers a valid action: anything that goes wrong inside holds the arm at the
        last grip for this step (and, after three in a row on a specialist's episode, rc_v1 takes it)."""
        self._t_call = time.monotonic()
        if not hasattr(self, "_last_grip"):
            self._last_grip: dict[str, float] = {}
            self._router_errors: dict[str, int] = {}
        try:
            ep_id = str(obs.get("episode_id"))
        except Exception:
            ep_id = "None"
        action, error = None, None
        try:
            text = obs.get("instruction")
            if not isinstance(text, str) or len(text) > MAX_INSTRUCTION:
                # The parser's time grows with the text (2 s for 100k characters, and the first step parses it
                # several times): no instruction is near this long, so the rest is cut; not a string: as text.
                obs = {**obs, "instruction": ("" if text is None else str(text))[:MAX_INSTRUCTION]}
            action = self._act(obs)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        checked = valid_action(action)
        if checked is None:
            if error is None:
                error = f"invalid action {str(action)[:120]}"
            checked = hold_action(self._last_grip.get(ep_id, 1.0))
            n = self._router_errors[ep_id] = self._router_errors.get(ep_id, 0) + 1
            try:
                step = int(obs.get("step", 0))
                print(f"[router] step {step}: router error ({error}); holding", flush=True)
                st = self.episodes.get(ep_id)
                notes = st.errors if isinstance(st, FilteredEpisode) else getattr(st, "notes", None)
                if isinstance(notes, list) and n <= 5:
                    notes.append(f"step {step}: router error ({error}); holding")
                if n >= 3 and isinstance(st, FilteredEpisode):     # the specialist path keeps failing: rc_v1
                    st.errors.append(f"step {step}: {n} router errors in a row, rc_v1 plans from here")
                    rc_st = EpisodeState()
                    rc_st.q_cmd = np.asarray(st.q_cmd, float).copy()
                    rc_st.notes.extend(st.notes)
                    self.rc.episodes[ep_id] = self.episodes[ep_id] = rc_st
                    self._router_errors[ep_id] = 0
            except Exception:
                pass
        else:
            self._router_errors[ep_id] = 0
        last = checked["actions"][-1] if checked["type"] == "action_chunk" else checked
        self._last_grip[ep_id] = float(last["gripper"])
        for d in (self._last_grip, self._router_errors):
            while len(d) > 16:
                d.pop(next(iter(d)))
        return checked

    def _act(self, obs: dict[str, Any]) -> dict[str, Any]:
        ep_id, step = str(obs.get("episode_id")), int(obs.get("step", 0))
        st = self.episodes.get(ep_id)
        if st is None:
            fam, owner = self.owner(str(obs.get("instruction", "")))
            note = ""
            if owner != "rc_v1" and owner not in WORDS_ONLY:
                try:
                    why, note = self._decline(owner, obs)
                    if why is None and self.delegates[owner].busy:
                        why = "an abandoned call of it is still running"
                except Exception as exc:      # the check itself failed: unclear, so rc_v1
                    why = f"precondition check failed ({type(exc).__name__}: {exc})"
                if why is not None:
                    self.route_notes[ep_id] = f"route: {fam} -> {owner} declined ({why}) -> rc_v1"
                    print(f"[router] {self.route_notes[ep_id]}", flush=True)
                    if len(self.route_notes) > 8:
                        self.route_notes.pop(next(iter(self.route_notes)))
                    owner = "rc_v1"
            st = FilteredEpisode(owner, fam, Mover(self.rc.kin)) if owner != "rc_v1" else "rc_v1"
            if note and owner != "rc_v1":
                st.errors.append(note)
            self.episodes[ep_id] = st
            if len(self.episodes) > 8:
                self.episodes.pop(next(iter(self.episodes)))
            if st == "rc_v1" and time.monotonic() - self._t_call > DEFER_S:
                return hold_action(1.0)   # the routing checks (goal pictures) used this call: rc_v1 from the next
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
                why = None
                if WATCHDOG:
                    try:
                        q = np.asarray(obs["proprio"]["joint_pos"], float)
                        why = watchdog(st, step, q, float(obs["proprio"]["gripper"]),
                                       WATCH.get(st.family, WATCH_DEFAULT))
                    except Exception as exc:   # the watchdog is a guard only: its own failure changes nothing
                        if not any("watchdog failed" in e for e in st.errors):
                            st.errors.append(f"step {step}: watchdog failed ({type(exc).__name__}: {exc})")
                if why is not None:
                    action = self._hand_back(st, ep_id, obs, f"watchdog: {why}")
                else:
                    try:
                        action = self.delegates[st.owner].act(st, obs)
                    except Exception as exc:
                        action = self._hand_back(st, ep_id, obs, f"failed ({type(exc).__name__}: {exc})")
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
