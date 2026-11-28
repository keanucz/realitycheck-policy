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
"""
from __future__ import annotations

import os
import time
from typing import Any, Callable

import numpy as np

try:
    from rc_sdk.policy import Policy
except ImportError:  # pragma: no cover
    Policy = object

from .rc_v1.geometry import CELL
from .rc_v1.instructions import parse_goals
from .rc_v1.policy import EpisodeState, NataliePolicyV1
from .rc_v1.strategy import J1_RANGE, J3_RANGE, Mover

HOME_Q = np.asarray(CELL["home_q"], float)
MAX_DELTA = 0.05
CATCHUP_TOL = 0.002        # rad: a non-synced delegate is asked again once the command is this close to its own
CATCHUP_MAX_STEPS = 60     # at most this many catch-up steps in a row (contact can keep the command short)
LEAN_STACK_PLAN = os.environ.get("RC_LEAN_STACK_PLAN", "0") == "1"   # lean_stack's wrist-survey washer plan (see load_lean_stack)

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

    @property
    def notes(self) -> list[str]:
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
            acts = out.get("actions", []) if out.get("type") == "action_chunk" else [out]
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


class RouterPolicy(Policy):
    """Manifest entry_point: "policy.router:RouterPolicy"."""

    def load(self) -> None:
        t0 = time.time()
        self.rc = NataliePolicyV1()
        self.rc.load()
        self.episodes: dict[str, Any] = {}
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
            if d is not None and (d.accepts is None or d.accepts(instruction)):
                return fam, name
        return fam, "rc_v1"

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        ep_id, step = str(obs.get("episode_id")), int(obs.get("step", 0))
        st = self.episodes.get(ep_id)
        if st is None:
            fam, owner = self.owner(str(obs.get("instruction", "")))
            if owner != "rc_v1":
                st = FilteredEpisode(owner, fam, Mover(self.rc.kin))
            else:
                st = "rc_v1"
            self.episodes[ep_id] = st
            if len(self.episodes) > 8:
                self.episodes.pop(next(iter(self.episodes)))
        if isinstance(st, FilteredEpisode):
            if step in st.cache:
                return st.cache[step]
            try:
                action = self.delegates[st.owner].act(st, obs)
            except Exception as exc:  # the delegate failed: rc_v1 takes over from the command as it stands
                st.errors.append(f"step {step}: {st.owner} {type(exc).__name__}: {exc}; rc_v1 takes over")
                print(f"[router] {st.errors[-1]}", flush=True)
                rc_st = EpisodeState()
                rc_st.q_cmd = st.q_cmd.copy()
                rc_st.notes.extend(st.notes)
                self.rc.episodes[ep_id] = rc_st
                self.episodes[ep_id] = "rc_v1"
                return self.rc.act(obs)
            st.cache[step] = action
            if len(st.cache) > 64:
                st.cache.pop(min(st.cache))
            return action
        action = self.rc.act(obs)
        rc_st = self.rc.episodes.get(ep_id)
        if rc_st is not None and self.episodes.get(ep_id) == "rc_v1":
            self.episodes[ep_id] = rc_st   # the evaluation tools read phase/notes/mover from here
            rc_st.notes.insert(0, f"route: {family(str(obs.get('instruction', '')))} -> rc_v1")
        return action
