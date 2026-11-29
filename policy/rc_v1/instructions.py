"""Instruction text -> ordered list of goals: which part (shape, size rule, spatial rule) goes to which seat.

Covers every phrasing in the pack's task files (engine/rc_engine/tasks/assets/tasks/*.json) and the goal
shapes the engine can express (tabletop.Goal): a part in a seat (tray, a bolt's matching hole, a nut's
matching hex pocket), a bolt standing in the tray, a washer around a standing bolt, a bolt through a washer.
Behaviour is driven by the text and the cameras only, never by the hidden task id.
"""
from __future__ import annotations

import os
import re

PART_RE = re.compile(r"\b(bolts?|nuts?|washers?)\b")
SEAT_RE = re.compile(r"\b(tray|hex pocket|pocket|hole|bore)\b")
NEAR_RE = re.compile(r"\b(?:nearer|nearest|closer|closest)\s+(?:to\s+)?the\s+(tray|robot)\b")
SMALL_RE = re.compile(r"\b(small|smaller|smallest|shorter|shortest|thinner|little)\b")
LARGE_RE = re.compile(r"\b(large|larger|largest|big|bigger|biggest|longer|longest|thicker)\b")
STAND_RE = re.compile(r"\b(stand|standing|upright|on its head|head down|head-down)\b")
STACK_RE = re.compile(r"\b(onto|over|around|through|on top of)\b")
SIZE_BEFORE_RE = re.compile(r"\bm(\d{2})(?:x\d+)?\s+(?:\w+\s+)?$")       # "the M24 bolt", "M33 washer"
SIZE_AFTER_RE = re.compile(r"^\w+\s+m(\d{2})(?:x\d+)?\b")                  # "bolt m30x100" (drawing names)
SEAT_SIZE_WORD_RE = re.compile(r"\b(?:small|smaller|smallest|large|larger|largest|big|bigger|biggest)\s+"
                               r"(?:m\d{2}\s+)?(?:hex\s+)?(?:hole|bore|pocket|tray)\b")
BASE_MENTION_RE = re.compile(r"\b(?:through|onto|over|around|on top of)\s+(?:the|it|its)\s+(?:m\d{2}\s+)?$")
SEAT_SIZE_RE = re.compile(r"\bm(\d{2})\s+(?:hex\s+)?(?:bore|hole|pocket)\b")
# RC_PARSE_REWRITES: seat words in the plural ("into their matching holes"), one seat shared by parts named
# together ("Put the M24 nut and the M36 nut in their hex pockets"), and "both / two / three bolts" as that many
# goals. Pack wordings name one part per seat in the singular: unchanged.
SEAT_ANY_RE = re.compile(r"\b(trays?|hex pockets?|pockets?|holes?|bores?)\b")
COUNT_RE = re.compile(r"(?<!of )(?<!of the )(?<!between )(?<!between the )(?<!among )(?<!among the )"
                      r"\b(both|two|three|all three|all two)\s+(?:of\s+the\s+)?(?:(?:m\d{2}(?:x\d+)?|hex|\w+)\s+)?"
                      r"(bolts|nuts|washers)\b")


def _shape(word: str) -> str:
    return word.rstrip("s")


# ---------------------------------------------------------------------------------------------------------------
# Canonical fallback for the hidden families (stack, ring, stand) and their tray look-alike. The clause parser
# below binds seats and stack bases by word order, so many unseen wordings of the same task ("...then push the
# bolt through the middle of the washer", "Before sliding the bolt through it, lay the washer over the bore",
# "Onto the standing bolt, slip the washer") come out as no family, or as two unrelated goals. When the words
# carry clear positive evidence of one of these tasks and the clause parse does not already read that task, the
# instruction is parsed as the pack's own wording of it, with the sizes the words name. Evidence is read after
# the decoy side notes are cut ("..., leaving the M16 bolt alone", "Ignore the nut", "not the M16 bolt"), and a
# clear conflict (a nut, a tray or a pocket named for a stack; a bore named for a ring) blocks it.
# RC_PARSE_CANONICAL=0 turns this off (the clause parse only, as before).
CANONICAL = os.environ.get("RC_PARSE_CANONICAL", "1") == "1"
# RC_PARSE_STACK_EVIDENCE=0: a wording that names a washer, a bolt and a bore (any synonym) is parsed exactly as
# before all of this (48f4640: no stack evidence, no typo or '24-millimetre' fix, no through-the-washer seat, no
# side-note fallback), so every stack wording keeps its old goals and its old owner and inner plan in lean_stack.
STACK_EVIDENCE = os.environ.get("RC_PARSE_STACK_EVIDENCE", "1") == "1"
# RC_PARSE_POSE_EVIDENCE=0 turns off: the extra stand-goal pose words ("threaded end up", "threads pointing up",
# "tip / point / shank up", "head at the bottom", "inverted"), and the rule that a pose word only sets a goal pose
# for a bolt into the tray ("the nut standing on a flat", "the bolt that is standing on its head ... into its
# hole", "It should stand upright with its head on top" describe the part, so the goal keeps its seat).
POSE_EVIDENCE = os.environ.get("RC_PARSE_POSE_EVIDENCE", "1") == "1"
# RC_PARSE_REWRITES=0 turns off: a hole named by the bolt it fits ("the hole that matches the M24 bolt") is not a
# bolt to move (no stack reading from it), spatial selectors ("nearer the tray") are not a tray, and when no goal
# would be left although a part and a seat are named, the one part goes to the one seat.
REWRITES = os.environ.get("RC_PARSE_REWRITES", "1") == "1"
_STACK_WORDS_RE = (re.compile(r"\b(?:washers?|rings?|spacers?|shims?)\b"),
                   re.compile(r"\b(?:bolts?|screws?|fasteners?|studs?)\b"),
                   re.compile(r"\b(?:bores?|holes?|openings?|sockets?|boreholes?)\b"))


def stack_like(text: str) -> bool:
    """The words (typos read as their word) name a washer, a bolt and a bore: the stack's vocabulary."""
    try:
        from .instruction_words import _fix_typos
        text = _fix_typos(text)
    except Exception:
        pass
    t = text.lower()
    return all(p.search(t) for p in _STACK_WORDS_RE)

_SIDE_NOTE_RE = re.compile(
    r"(?:(?:[,;]\s*|\s+(?:and|but|while)\s+|^|(?<=[.!?])\s*)(?:(?:please|kindly|and|but|while)\s+)?"
    r"(?:leaving\b|leave\b|ignore\b|keep\b|keeping\b)"
    r"|\b(?:without|ignoring|do not|don't|dont|never|avoid|not the|except|making sure not|taking care not|"
    r"careful not)\b)"
    r"(?!\s+(?:it|them)\b)[^.;!?,]*")
_DECOY_SENTENCE_RE = re.compile(r"(?:^|(?<=[.;!?]))[^.;!?]*\b(?:is|are)\s+(?:a|an|the|just)?\s*(?:decoys?|distractors?)\b"
                                r"[^.;!?]*")
# "...; the washer stays on the table", "while the M16 bolt remains where it is": a part that is to stay put
_STAYS_RE = re.compile(r"(?:[,;]\s*|\s+(?:and|but|while|whereas)\s+|^|(?<=[.!?])\s*)"
                       r"(?:(?:the|a|all|every|other|small|smaller|large|larger|m\d{2}(?:x\d+)?)\s+){0,4}"
                       r"(?:bolts?|nuts?|washers?|parts?|rest|clutter|everything(?: else)?|others?)\s+"
                       r"(?:stays?|remains?|must stay|should stay|is to stay|are to stay)\s+(?:on the table|where (?:it|they) "
                       r"(?:is|are|lies|lie)|put|untouched|still|in place|on the bench|out of|away from|off)\b[^.;!?,]*")
_HOLE = r"\b(?:bores?|holes?)\b"
_STACK_THROUGH_RE = re.compile(r"\bthrough\b")
_ONTO_RE = re.compile(r"\b(?:around|round|onto|over|on|atop|on top of|encircl\w*|down)\b")
_STAND_STATE_RE = re.compile(
    r"\b(?:standing|upright|vertical|leaning|lying)\s+(?=(?:m\d{2}(?:x\d+)?\s+)?(?:hex\s+)?bolts?\b)"
    r"|\b(?:that|which)\s+(?:is|are|stands|lies|leans)\s+(?:standing|upright|leaning|lying|vertical)?[^,.;]*"
    r"|\b(?:standing|lying|leaning)\s+(?:on|in|against|next to|by|near|beside)\s+the\s+"
    r"(?:table|fixture|block|bench|floor|other)\b")
_STAND_GOAL_RE = re.compile(
    r"\bstand\b|\bstands\b|\bupright\b|\bon its head\b|\bhead[- ]?down\b|\bvertical(?:ly)?\b|\bhead first\b|"
    r"\bupside[- ]down\b|\bshank\s+(?:points?\s+|pointing\s+)?(?:straight\s+)?up\b|\bshank up\b|"
    r"\bhead\s+(?:at|on|resting on|against)\s+the\s+(?:bottom|floor)\b|\bon end\b|\bstanding\b")


_STATE_SENTENCE_RE = re.compile(
    r"(?:^|(?<=[.;!?]))\s*(?:the|a|one)\s+(?:(?:m\d{2}(?:x\d+)?|\w+)\s+){0,2}(?:bolts?|nuts?|washers?)\s+"
    r"(?:is|are)\s+(?:currently\s+|already\s+|now\s+)?(?:standing|lying|leaning|upright|vertical|resting|sitting)\b"
    r"(?![^.;!?]*\btray\b)[^.;!?]*[.;!?]")
_STAND_GOAL_EXTRA_RE = re.compile(
    r"\bthread(?:s|ed)?(?:\s+end)?\s+(?:is\s+|are\s+)?(?:pointing\s+|facing\s+|sticking\s+)?(?:straight\s+)?up(?:wards?)?\b"
    r"|\b(?:tip|point|end|shaft|stem|shank)\s+(?:is\s+)?(?:pointing\s+|facing\s+|sticking\s+)?(?:straight\s+)?up(?:wards?)?\b"
    r"|\bhead[- ]?first\b|\bhead\s+downwards?\b|\binverted\b"
    r"|\bhead\s+(?:at|on|against|touching|resting on|on to)\s+the\s+(?:bottom|floor|base)\b"
    r"|\bwith\s+(?:its|the)\s+head\s+(?:down|underneath|at the bottom|on the bottom)\b")
# nuts and washers lying, standing on a flat / on edge: their current state, never a goal
_PART_STATE_RE = re.compile(r"\b(?:standing|lying|resting|sitting)\s+(?:on\s+(?:a|its|one)\s+(?:flat|side|edge|face)|"
                            r"on\s+edge|flat|on its side)\b|\b(?:lying|laid)\s+flat\b")
_NEAR_SPAN_RE = re.compile(r"\b(?:nearer|nearest|closer|closest|further|farther|furthest|farthest)\s+(?:to|from)?\s*"
                           r"the\s+(?:tray|robot)\b")
# "the hole that matches the M24 bolt", "the bore for the largest bolt": a hole, named by the bolt it fits
_HOLE_REF_RE = re.compile(r"\b(?:the\s+|its\s+|a\s+)?(bores?|holes?)\s+(?:(?:that|which)\s+(?:matches|fits|suits|takes|"
                          r"is sized for|is for|matches the size of)|for|sized for|matching)\s+(?:the\s+|a\s+)?"
                          r"((?:\w+\s+){0,2}?)bolts?\b")


def _hole_ref(m: re.Match) -> str:
    words = m.group(2)
    size = re.search(r"\bm\d{2}\b", words)
    rel = re.search(r"\b(?:small|smaller|smallest|large|larger|largest|big|bigger|biggest|short|shorter|shortest|"
                    r"long|longer|longest)\b", words)
    lead = size.group(0) + " " if size else (rel.group(0) + " " if rel else "")
    return f" the {lead}{m.group(1)}"


def _evidence_text(text: str) -> str:
    """Lower-case, normalised words with the decoy side notes cut."""
    t = " ".join(text.lower().split())
    t = _DECOY_SENTENCE_RE.sub(" ", t)
    t = _STAYS_RE.sub(" ", t)
    t = _SIDE_NOTE_RE.sub(" ", t)
    if REWRITES:
        t = _NEAR_SPAN_RE.sub(" ", t)
        t = _HOLE_REF_RE.sub(_hole_ref, t)
    return " " + " ".join(t.split()) + " "


def _sizes(t: str, before: str) -> list[int]:
    return [int(m.group(1)) for m in re.finditer(r"\bm(\d{2})(?:x\d+)?\s+(?:\w+\s+)?" + before, t)]


def _relative(t: str, noun: str) -> str:
    m = re.search(r"\b(small|smaller|smallest|short|shorter|shortest|thinner|little|large|larger|largest|big|bigger|"
                  r"biggest|long|longer|longest|thicker)\s+(?:\w+\s+)?" + noun, t)
    if not m:
        return ""
    return "smaller" if SMALL_RE.search(m.group(1)) or m.group(1) == "short" else "larger"


def _light_normalise(text: str) -> str:
    """instruction_words' word-level rewrites only (typos, polite wrapper, sizes as M24, part and seat synonyms),
    without its clause reordering, so a side note stays where it was written."""
    try:
        from . import instruction_words as iw
    except ImportError:
        return text
    if iw.TYPO_FIX:
        text = iw._fix_typos(text)
    return iw._normalise_vocab(iw._normalise_metric_sizes(iw._strip_polite(text)))


def canonical(text: str) -> tuple[str, str] | None:
    """(family, the pack wording of that task) when the words clearly name a stack, ring or stand task, else None.
    `text` is the instruction as given (word-level normalisation happens here)."""
    t = _evidence_text(_light_normalise(text))
    has = lambda p: re.search(p, t) is not None
    washer, bolt, hole = has(r"\bwashers?\b"), has(r"\bbolts?\b"), has(_HOLE)
    nut, tray, pocket = has(r"\bnuts?\b"), has(r"\btray\b"), has(r"\bpockets?\b")
    if washer and bolt and hole and not (nut or tray or pocket):
        together = has(r"\b(?:bolt and (?:the )?washer|washer and (?:the )?bolt)\b.*\b(?:together|stack\w*|assembl\w*)\b"
                       r"|\b(?:together|stack\w*|assembl\w*)\b.*\b(?:bolt and (?:the )?washer|washer and (?:the )?bolt)\b")
        # Any one of these, the bolt never being the washer's base on the way to the bore:
        #   the washer is put on the bore ("washer ... over / on / atop / aligned with ... the M24 bore", "cover
        #   the bore with the washer"; the only task with a washer on a bore is the stack, so a bolt named with it
        #   is the one through it: "Secure the washer over the M30 bore with the M30 bolt"),
        #   the bolt goes through the washer and into the bore ("Put the M24 bolt through the washer and into the
        #   M24 bore", "...so that it passes through the washer"),
        #   the bolt goes into the bore with the washer under its head ("...into the M24 bore with the washer
        #   underneath its head", "Insert the M24 bolt, with the washer on it, into the M24 bore"),
        #   the washer goes onto the bolt, then the bolt is put into the bore,
        #   "stack / assemble" the washer and the bolt on the bore.
        no_bolt = r"(?:(?!\bbolts?\b)[^.;,])*?"
        washer_on_bore = has(r"\bwashers?\b" + no_bolt + r"\b(?:over|on|onto|atop|above|across|on top of|upon|"
                             r"concentric\w*|with|to|against)\b" + no_bolt + r"\b(?:bores?|holes?)\b"
                             r"|\b(?:bores?|holes?)\b[^.;,]*?\bwith (?:the |a )?washer\b")
        through_washer = has(r"\bthrough\s+(?:the\s+|a\s+)?(?:washers?\b|hole in the washer\b|washer's\b|"
                             r"middle of the washer\b|cent(?:re|er) of the washer\b)")
        under_head = has(r"\bwith (?:the |a )?washers?\s+(?:under|underneath|beneath|below|between|on it|on its|"
                         r"around|round|on the shank)")
        onto_bolt_then_bore = has(r"\bwashers?\b[^.;]*?\b(?:on|onto|over|around|round)\s+(?:the\s+|its\s+)?"
                                  r"(?:m\d{2}(?:x\d+)?\s+)?bolt\b[^.;]*?\b(?:insert|put|push|drive|slide|lower|place|"
                                  r"fit|seat|thread|drop|guide|set)\b[^.;]*?\b(?:into|in)\s+(?:the|its)\b[^.;]*?"
                                  r"\b(?:bores?|holes?)\b")
        stack_verb = has(r"\b(?:stack|assemble)\b[^.;]*?\bwashers?\b[^.;]*?\bbolts?\b")
        if washer_on_bore or through_washer or under_head or onto_bolt_then_bore or stack_verb or together:
            sizes = _sizes(t, r"(?:hex\s+)?(?:bores?|holes?)\b") or _sizes(t, r"(?:hex\s+)?bolts?\b")
            sizes = [s for s in sizes if s != 33]
            if sizes and len(set(sizes)) == 1:
                s = sizes[0]
                return "stack", f"Centre the washer over the M{s} bore, then insert the M{s} bolt through it."
            return "stack", "Centre the washer over the bore, then insert the bolt through it."
        return None
    if washer and bolt and not (hole or nut or tray or pocket) and not _STACK_THROUGH_RE.search(t):
        if len(re.findall(r"\bbolts?\b", t)) == 1 and _ONTO_RE.search(t):
            sizes = [s for s in _sizes(t, r"(?:hex\s+)?bolts?\b") if s != 33]
            rel = _relative(t, r"(?:\w+\s+)?bolts?\b")
            if sizes and len(set(sizes)) == 1:
                return "ring", f"Place the M33 washer around the standing M{sizes[0]} bolt."
            return "ring", f"Place the M33 washer around the {rel + ' ' if rel else ''}standing bolt."
        return None
    if bolt and tray and not (washer or hole or nut or pocket):
        if len(re.findall(r"\bbolts?\b", t)) != 1:
            return None
        state_cut = _STAND_STATE_RE.sub(" ", _STATE_SENTENCE_RE.sub(" ", t) if REWRITES else t)
        goal = _STAND_GOAL_RE.search(state_cut) or (POSE_EVIDENCE and _STAND_GOAL_EXTRA_RE.search(state_cut))
        sizes = _sizes(t, r"(?:hex\s+)?bolts?\b") or [int(m.group(1)) for m in re.finditer(r"\bbolt\s+m(\d{2})", t)]
        rel = _relative(t, r"bolts?\b")
        name = f"M{sizes[0]} bolt" if sizes and len(set(sizes)) == 1 else (f"{rel} bolt" if rel else "bolt")
        if goal:
            return "stand", f"Stand the {name} on its head inside the tray."
        return "tray", f"Place the {name} in the tray."
    return None


def _structure(goals: list[dict]) -> str:
    """The family a goal list has, for the canonical fallback only (policy/router.py's family_of decides routes)."""
    if len(goals) == 1:
        g = goals[0]
        if g["shape"] == "washer" and g.get("on") == "bolt" and not g.get("seat"):
            return "ring"
        if g["shape"] == "bolt" and g.get("pose") == "standing" and g.get("seat") == "tray" and not g.get("on"):
            return "stand"
        if g.get("seat") == "tray" and not g.get("pose") and not g.get("on"):
            return "tray"
    if (len(goals) == 2 and goals[0]["shape"] == "washer" and goals[0].get("seat") == "hole"
            and goals[1]["shape"] == "bolt" and goals[1].get("on") == "washer" and goals[1].get("seat") == "hole"
            and not any(g.get("pose") for g in goals)):
        return "stack"
    plain = all(not g.get("on") and not g.get("pose") for g in goals)
    if plain and len(goals) == 1 and goals[0]["shape"] == "bolt" and goals[0].get("seat") == "hole":
        return "bore"
    if plain and len(goals) == 1 and goals[0]["shape"] == "nut" and goals[0].get("seat") == "pocket":
        return "pocket"
    if (plain and len(goals) == 2 and {g["shape"] for g in goals} == {"bolt", "nut"}
            and all(g.get("seat") == ("hole" if g["shape"] == "bolt" else "pocket") for g in goals)):
        return "assembly"     # pair or the public fixture task
    if plain and goals and all(g.get("seat") == "tray" for g in goals):
        return "tray"
    return "other"


def parse_goals(text: str) -> list[dict]:
    """Ordered goals: {shape, size, near, seat, pose, on, ordered}. seat is tray|hole|pocket|None;
    `on` names a shape the part stacks on (washer over a hole, washer around a bolt), else None."""
    try:  # unseen phrasings -> the words below (screw -> bolt, bin -> tray, ...); pack wordings unchanged
        from .instruction_words import normalise
    except ImportError:  # run as a plain file (tools that load this module by path)
        normalise = None
    raw = text
    legacy = not STACK_EVIDENCE and stack_like(raw)
    if normalise is not None:
        try:
            text = normalise(text, legacy=True) if legacy else normalise(text)
        except Exception:
            pass
    goals = _parse_clauses(text, legacy)
    if POSE_EVIDENCE and not legacy:
        for g in goals:     # a pose word on a part that is not a bolt going into the tray describes the part
            if g.get("pose") == "standing" and not (g["shape"] == "bolt" and g.get("seat") in ("tray", None)
                                                    and not g.get("on")):
                g["pose"] = None
    if CANONICAL and not legacy:
        try:
            found = canonical(raw)
        except Exception:
            found = None
        if found is not None:
            fam, wording = found
            have = _structure(goals)
            # a tray reading only replaces a stand reading whose pose word described the part, not the goal
            if fam != have and (fam != "tray" or have == "stand"):
                alt = _parse_clauses(wording)
                if _structure(alt) == fam:
                    return alt
        if _structure(goals) == "other":
            # a decoy side note the normaliser left in ("...into its bore but leave the M12 washer", "...while
            # leaving the small nut on the table") adds a goal for the decoy: parse the words without the notes
            # and keep that reading when it is one clean task
            try:
                cut = _evidence_text(raw).strip()
                alt = _parse_clauses(normalise(cut) if normalise is not None else cut) if cut else []
            except Exception:
                alt = []
            if alt and _structure(alt) != "other":
                return alt
    if REWRITES and not legacy and text and not any(_supported(g) for g in goals):
        single = _single_goal(text)     # the normalised words: a prohibition the normaliser dropped stays dropped
        if single:
            return single
    return goals


def _supported(goal: dict) -> bool:
    """policy.supported(), here so the parser can tell when it would leave nothing to do."""
    if goal["shape"] is None:
        return False
    if goal.get("pose") == "standing":
        return goal["shape"] == "bolt" and goal["seat"] == "tray"
    if goal.get("on"):
        return ((goal["shape"] == "bolt" and goal["on"] == "washer" and goal["seat"] == "hole")
                or (goal["shape"] == "washer" and goal["on"] == "bolt"))
    return (goal["seat"] == "tray" or (goal["seat"] == "pocket" and goal["shape"] == "nut")
            or (goal["seat"] == "hole" and goal["shape"] in ("bolt", "washer")))


def _single_goal(raw: str) -> list[dict]:
    """No supported goal, yet the words (side notes cut) name one kind of part and one kind of seat it can go to:
    that part to that seat, with the size words the instruction gives them."""
    t = _evidence_text(raw)
    t = _PART_STATE_RE.sub(" ", t)
    shapes = sorted({_shape(m.group(1)) for m in PART_RE.finditer(t)})
    seats = sorted({{"bore": "hole", "hex pocket": "pocket"}.get(m.group(1), m.group(1)) for m in SEAT_RE.finditer(t)})
    if len(shapes) != 1 or len(seats) != 1:
        return []
    shape, seat = shapes[0], seats[0]
    if not ((seat == "tray") or (seat == "pocket" and shape == "nut") or (seat == "hole" and shape in ("bolt", "washer"))):
        return []
    pm = re.search(r"((?:\b(?:m\d{2}(?:x\d+)?|small|smaller|smallest|large|larger|largest|big|bigger|biggest|short|"
                   r"shorter|shortest|long|longer|longest|thinner|thicker)\s+){0,2})" + shape + r"s?\b", t)
    sm = re.search(r"((?:\b(?:m\d{2}|small|smaller|smallest|large|larger|largest|big|bigger|biggest)\s+){0,2})"
                   r"(?:hex\s+)?" + {"hole": r"(?:hole|bore)", "pocket": r"(?:pocket)", "tray": r"tray"}[seat] + r"\b", t)
    part = f"{pm.group(1) if pm else ''}{shape}"
    place = f"{sm.group(1) if sm else ''}{seat}"
    goals = _parse_clauses(f"Put the {part} in the {place}.")
    return goals if goals and all(_supported(g) for g in goals) else []


def _parse_clauses(text: str, legacy: bool = False) -> list[dict]:
    t = " " + text.lower().replace(",", " ,") + " "
    ordered = bool(re.search(r"\bthen\b|\bfirst\b|\bbefore\b|\bafter\b", t))
    # Spatial conditions name the tray or the robot, which are not targets: pull them out first.
    near_spans = [(m.start(), m.end(), m.group(1)) for m in NEAR_RE.finditer(t)]
    masked = t
    for s, e, _ in near_spans:
        masked = masked[:s] + " " * (e - s) + masked[e:]
    parts = [(m.start(), _shape(m.group(1))) for m in PART_RE.finditer(masked)]
    # A part named as the base of a stack inside another part's clause ("insert the bolt through the washer
    # into the hole") is not a goal and must not end that clause: drop it before seats are bound.
    parts = [(pos, shape) for i, (pos, shape) in enumerate(parts)
             if not (i and BASE_MENTION_RE.search(masked[max(0, pos - 20):pos]))]
    plural = REWRITES and not legacy
    seat_re = SEAT_ANY_RE if plural else SEAT_RE
    seats = [(m.start(), m.group(1) if not plural else
              ("hex pocket" if m.group(1).startswith("hex") else m.group(1).rstrip("s")))
             for m in seat_re.finditer(masked)]
    counts = {m.start(2): {"both": 2, "two": 2, "all two": 2, "three": 3, "all three": 3}[m.group(1)]
              for m in COUNT_RE.finditer(masked)} if plural else {}
    goals = []
    for i, (pos, shape) in enumerate(parts):
        nxt = parts[i + 1][0] if i + 1 < len(parts) else len(masked)
        prev = parts[i - 1][0] if i else 0
        # The seat a part goes to is the first seat word after it (before the next part), else the
        # last one before it ("Seat the nut in its hex pocket" vs "...the nut, the hex pocket first").
        after = [s for s in seats if pos < s[0] < nxt]
        seat_word = after[0][1] if after else None
        window = SEAT_SIZE_WORD_RE.sub(" ", masked[prev:pos + 12])
        size = "small" if SMALL_RE.search(window) else "large" if LARGE_RE.search(window) else None
        near = next((w for s, e, w in near_spans if prev <= s < nxt + 40 and s > pos - 40), None)
        clause = masked[pos:nxt]
        on, on_mm, on_size = None, None, None
        m = STACK_RE.search(clause)
        if m:  # "washer around the standing bolt": the base is the next PART named before any seat word
            rest = masked[pos + m.end():]
            pm, sm = PART_RE.search(rest), seat_re.search(rest)
            if pm and (sm is None or pm.start() < sm.start()):
                on = _shape(pm.group(1))
                mb_on = SIZE_BEFORE_RE.search(rest[:pm.start()])
                on_mm = int(mb_on.group(1)) if mb_on else None
                base_words = rest[:pm.start()]
                on_size = "small" if SMALL_RE.search(base_words) else "large" if LARGE_RE.search(base_words) else None
        seat = {"tray": "tray", "hole": "hole", "bore": "hole", "hex pocket": "pocket", "pocket": "pocket"}.get(seat_word)
        mb = SIZE_BEFORE_RE.search(masked[max(prev, pos - 16):pos])
        ma = SIZE_AFTER_RE.search(masked[pos:pos + 24])
        size_mm = int((mb or ma).group(1)) if (mb or ma) else None
        ms = SEAT_SIZE_RE.search(clause)
        goals.append({"shape": shape, "size": size, "near": near, "seat": seat, "size_mm": size_mm,
                      "seat_mm": int(ms.group(1)) if ms else None,
                      # "standing" describes this part unless it is stacked on another (then it is the base's)
                      "pose": "standing" if (STAND_RE.search(clause) and on is None) else None,
                      "on": on, "on_mm": on_mm, "on_size": on_size, "ordered": ordered,
                      # the base part's size, for tools that read seat_size (parser_check): "m24" or a size rule
                      "seat_size": (f"m{on_mm}" if on_mm else on_size) if on else None})
        for _ in range(counts.get(pos, 1) - 1):      # "both bolts": one goal per bolt
            goals.append(dict(goals[-1]))
    if plural:
        # "the M24 nut and the M36 nut in their matching hex pockets": a part with no seat of its own, named just
        # before another part of the same kind with "and", shares that part's seat
        for i in range(len(goals) - 2, -1, -1):
            g, h = goals[i], goals[i + 1]
            between = masked[parts[i][0]:parts[i + 1][0]] if i + 1 < len(parts) else ""
            if (g["seat"] is None and g["on"] is None and h["seat"]
                    and ((g["shape"] == h["shape"] and g.get("size_mm") != h.get("size_mm")) or h["seat"] == "tray")
                    and re.fullmatch(r"\w+\s+(?:,\s+)?(?:and|&|plus)\s+(?:the\s+|a\s+)?(?:m\d{2}(?:x\d+)?\s+)?"
                                     r"(?:hex\s+)?", between)):
                g.update(seat=h["seat"], seat_mm=None, pose=h.get("pose"))
    # "...the washer over the M24 bore, then insert the bolt through it": the bolt goes into the same bore,
    # resting on the washer (the engine's {part, seat: <hole>, on: <washer>} goal).
    for i, g in enumerate(goals):
        if i and g["on"] == "washer" and g["seat"] == "hole" and g["seat_mm"] is None:
            prev = goals[i - 1]   # "...through the washer into the hole": the washer's bore
            if prev["shape"] == "washer" and prev["seat"] == "hole":
                g["seat_mm"] = prev.get("seat_mm")
        if i and g["seat"] is None and g["on"] is None and g["shape"] == "bolt" and re.search(r"\bthrough\b", t):
            prev = goals[i - 1]
            if prev["shape"] == "washer" and prev["seat"] == "hole":
                g.update(seat="hole", on="washer", seat_mm=prev.get("seat_mm"))
        if not legacy and i and g["seat"] is None and g["on"] == "washer" and g["shape"] == "bolt":
            prev = goals[i - 1]   # "...then thread the M24 bolt through the washer": the washer's bore
            if prev["shape"] == "washer" and prev["seat"] == "hole":
                g.update(seat="hole", seat_mm=g.get("seat_mm") or prev.get("seat_mm"))
    # A part named only as the base of a stack ("onto the bolt") is not a goal of its own.
    bases = {g["on"] for g in goals if g["on"]}
    goals = [g for g in goals if g["seat"] or g["on"] or g["shape"] not in bases]
    # Drop pure back-references with no seat of their own ("pick up the bolt and place it in the tray").
    merged = []
    for g in goals:
        if merged and g["seat"] is None and g["on"] is None and merged[-1]["shape"] == g["shape"]:
            continue
        if merged and merged[-1]["seat"] is None and merged[-1]["on"] is None and merged[-1]["shape"] == g["shape"]:
            merged[-1] = {**g, "size": g["size"] or merged[-1]["size"], "near": g["near"] or merged[-1]["near"]}
            continue
        merged.append(g)
    return merged


if __name__ == "__main__":
    import json
    import sys
    for line in sys.stdin:
        if line.strip():
            print(line.strip(), "->", json.dumps(parse_goals(line)))
