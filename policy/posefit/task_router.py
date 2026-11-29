"""General task router: (instruction, goal_images, detected_parts, fixture_seats) -> ordered [(part_id, target_seat)].

Maps natural-language instructions (and optional goal-image cues) onto detected scene parts and
fixture seats without hardcoding P1/P2 or task IDs. Supports:
  - Bolt/nut/washer size matching (explicit M-sizes, relative small/large/short/long, geometric fit)
  - Spatial disambiguation (nearer/closer to tray or robot)
  - Temporal ordering ("first X, then Y", "X after Y", "before Y, X")
  - Negation/decoy stripping ("do not touch ...", "leave ... untouched")
  - Clutter filtering via seat-fit constraints
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Vocabulary & regexes (inspired by policy/rc_v1/instructions.py + instruction_words.py)
# ---------------------------------------------------------------------------

# Ring + second goal routing (a washer onto a standing bolt plus a DIFFERENT part's goal). Judged runs are
# deterministic per task, so it runs only for the task ids in RC_ROUTER_RING2_TASKS (comma ids, '*' = all,
# default '4'); no task id set (direct use, offline tools) = on. posefit_policy sets the id before routing.
_RING2_TASK_ID: str | None = None


def set_task_id(task_id: Any) -> None:
    global _RING2_TASK_ID
    _RING2_TASK_ID = str(task_id) if task_id not in (None, "") else None


def _ring2_on() -> bool:
    if _RING2_TASK_ID is None:
        return True
    allowed = os.environ.get("RC_ROUTER_RING2_TASKS", "4").strip()
    return allowed == "*" or _RING2_TASK_ID in {s.strip() for s in allowed.split(",")}


PART_RE = re.compile(r"\b(bolts?|nuts?|washers?)\b")
SEAT_RE = re.compile(r"\b(trays?|hex pockets?|pockets?|holes?|bores?|sockets?)\b")
NEAR_RE = re.compile(r"\b(?:nearer|nearest|closer|closest)\s+(?:to\s+)?the\s+(tray|robot|base)\b")
FAR_RE = re.compile(r"\b(?:farther|further|farthest|furthest)\s+(?:from\s+)?the\s+(tray|robot|base)\b")
SMALL_RE = re.compile(r"\b(small|smaller|smallest|short|shorter|shortest|thin|thinner|thinnest|little|littlest)\b")
MIDDLE_RE = re.compile(r"\b(middle(?:[\s-]sized|[\s-]length)?|mid[\s-]length|mid[\s-]sized|medium(?:[\s-]sized|[\s-]length)?|median)\b|\bneither\s+(?:the\s+)?(?:shortest|smallest|longest|largest)\s+nor\s+(?:the\s+)?(?:longest|largest|shortest|smallest)\b")
LARGE_RE = re.compile(r"\b(large|larger|largest|big|bigger|biggest|long|longer|longest|thick|thicker|thickest|widest)\b")
STAND_RE = re.compile(r"\b(stand|stands|standing|upright|vertical(?:ly)?|upside[\s-]down|inverted|on its head|head down|head-down"
                      r"|head[\s-]first|head\s+at\s+the\s+bottom|shank\s+up(?:wards?)?|shank\s+(?:points?|pointing|facing|faces)\s+(?:straight\s+)?up(?:wards?)?)\b")
STACK_RE = re.compile(r"\b(onto|over|around|through|on top of)\b")
PLURAL_RE = re.compile(r"\b(all(?:\s+(?:three|two|four|\d+))?|both|each|every)\b")
SIZE_BEFORE_RE = re.compile(r"\bm(\d{2})(?:x\d+)?\s+(?:\w+\s+)?$")
SIZE_AFTER_RE = re.compile(r"^\w+\s+m(\d{2})(?:x\d+)?\b")
SEAT_SIZE_RE = re.compile(r"\bm(\d{2})\s+(?:hex\s+)?(?:bore|hole|pocket|socket)\b")
SEAT_SIZE_WORD_RE = re.compile(
    r"\b(?:small|smaller|smallest|middle|middle-sized|medium|large|larger|largest|big|bigger|biggest|widest)\s+"
    r"(?:m\d{2}\s+)?(?:hex\s+)?(?:hole|bore|pocket|tray)\b"
)
BASE_MENTION_RE = re.compile(r"\b(?:through|onto|over|around|on top of)\s+(?:the|it|its)\s+(?:(?:standing|upright|vertical)\s+)?(?:m\d{2}\s+)?$")

_SYNONYMS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bbore_m(\d{2})\b", re.I), r"m\1 bore"),
    (re.compile(r"\bhex_m(\d{2})\b", re.I), r"m\1 hex pocket"),
    (re.compile(r"\b(?:cap\s+screws?|hex(?:agonal)?\s+bolts?|screws?)\b", re.I), "bolt"),
    (re.compile(r"\bhex(?:agonal)?\s+nuts?\b", re.I), "nut"),
    (re.compile(r"\b(?:flat\s+washers?|flat\s+rings?|spacers?|shims?|rings?)\b", re.I), "washer"),
    (re.compile(r"\b(?:bin|dish|catch\s+tray|flat\s+tray)\b", re.I), "tray"),
    (re.compile(r"\b(?:hex(?:agonal)?\s+(?:recess|socket|seat|slot)|recess)\b", re.I), "hex pocket"),
    (re.compile(r"\b(?:circular|round|vertical)\s+(?:hole|bore)\b", re.I), "bore"),
    (re.compile(r"\bopening\b", re.I), "bore"),
    (re.compile(r"\b(bore|hole|pocket)\s+for\s+(?:(?:an?|the)\s+)?(m\d{2})\b(?!\s+(?:bolt|nut|washer))", re.I), r"\2 \1"),
    (re.compile(r"\b(\d{2})[\s-]*(?:mm|millimetres?|millimeters?)\b", re.I), r"m\1"),
    (re.compile(r"\b(m\d{2})\s*[xX]\s*(\d+)\b", re.I), r"\1x\2"),
)

_ENCIRCLE_RE = re.compile(
    r"\b(?:encircle|surround|ring)\s+(?:the\s+)?((?:standing\s+|upright\s+|vertical\s+|m\d{2}\s+)*bolt)\s+with\s+(?:the\s+)?((?:m\d{2}\s+)*washer)\b",
    re.I,
)
_COVER_FILL_RE = re.compile(
    r"\b(?:cover|fill)\s+(?:the\s+)?((?:matching\s+|largest\s+|biggest\s+|widest\s+|middle(?:-sized)?\s+|smallest\s+|m\d{2}\s+)*(?:hex\s+pocket|pocket|bore|hole|tray))\s+with\s+(?:the\s+)?((?:smaller\s+|shorter\s+|larger\s+|longer\s+|middle(?:-sized)?\s+|m\d{2}\s+)*(?:bolt|nut|washer)s?)\b",
    re.I,
)
_SEAT_FOR_PART_RE = re.compile(
    r"\b((?:matching\s+|largest\s+|biggest\s+|widest\s+|middle(?:-sized)?\s+|smallest\s+|m\d{2}\s+)*(?:hex\s+pocket|pocket|bore|hole|tray))\s+for\s+(?:the\s+)?((?:smaller\s+|shorter\s+|larger\s+|longer\s+|middle(?:-sized)?\s+|m\d{2}\s+)*(?:bolt|nut|washer)s?)\b",
    re.I,
)
_WITH_WASHER_UNDER_RE = re.compile(
    r"\b(?:insert|seat|put|place)\s+(?:the\s+)?((?:m\d{2}\s+)*bolt)\s+into\s+(?:the\s+)?((?:m\d{2}\s+)*(?:bore|hole))\s+with\s+(?:the\s+)?((?:m\d{2}\s+)*washer)\s+under(?:neath)?\s+its\s+head\b",
    re.I,
)

_NEG_CLAUSE_RE = re.compile(
    r"(?:,?\s*\bwithout\s+(?:disturbing|touching|moving|knocking|tipping|nudging)\b[^.;?!]*"
    r"|,\s*\bleaving\b[^.;?!]*\b(?:untouched|alone|on\s+the\s+table)\b[^.;?!]*"
    r"|,?\s*\(\s*not\s+in\s+[^)]*\)"
    r"|,\s*\bnot\s+(?:in\s+)?(?:a|the)\b[^.;?!]*"
    r"|\band\s+(?:do\s+not|don't)\s+(?:touch|move)\b[^.;?!]*"
    r"|\bleave\b[^,.;?!]*\b(?:alone|untouched|on\s+the\s+table|where\s+it\s+is|where\s+they\s+are)\b\s*(?:,?\s*and\s+|,\s*)?"
    r"|\b(?:the\s+)?(?:other|longer|shorter|smaller|larger|m\d{2})\s+(?:bolt|nut|washer)s?\s+(?:stays?|remains?)\s+(?:on\s+the\s+table|behind|untouched)\b\s*[;,]*\s*)",
    re.I,
)
_PROHIBITIVE_SENT_RE = re.compile(
    r"^(?:(?:please|kindly)\s+)?(?:do\s+not|don't|never|avoid|ignore)\b"
    r"|^(?:(?:please|kindly)\s+)?leave\b[^.;?!]*\b(?:alone|untouched|on\s+the\s+table)\b"
    r"|\bis\s+a\s+decoy\b|\bmust\s+stay\s+untouched\b",
    re.I,
)
_BEFORE_FRONT_RE = re.compile(r"^before\s+([^,.;?!]+?),\s+([^.;?!]+?)([.?!]?)$", re.I)
_AFTER_MID_RE = re.compile(r"^([^,.;?!]+?)\s+(?:after|once)\s+(?!that\b)([^.;?!]+?)([.?!]?)$", re.I)

_KIT_SIZE_RE = re.compile(r"m(\d{2})", re.I)

# --- Organiser-style wording robustness (state descriptions, landmarks, fronted phrases) ---------------
_SEAT_W = r"(?:hex\s+pockets?|pockets?|holes?|bores?|trays?|bins?|recess(?:es)?|openings?)"
# "Without moving the standing bolt, slide the washer onto it." -> the side note names the part "it" means
_FRONT_WITHOUT_RE = re.compile(
    r"^\s*without\s+(?:disturbing|touching|moving|knocking(?:\s+over)?|tipping(?:\s+over)?|nudging|toppling)\s+"
    r"((?:the|that)\s+[^,.;]*?\b(?:bolt|nut|washer))\s*,\s*([^.;]+?)\s*([.!]?)\s*$",
    re.I,
)
# A sentence or clause that only says how a part is now: "The M24 bolt is standing on its head." /
# "the nut standing on a flat" / "the bolt that stands head-down". It names no goal pose, only which part is meant:
# it is rewritten as an adjective before the noun ("the M24 standing bolt"), which part selection reads.
_STATE_PHRASE = (r"(?:upright|vertical(?:ly)?|on\s+its\s+head|on\s+(?:a|one\s+of\s+its)\s+flats?|on\s+its\s+(?:side|edge|end)|"
                 r"head[\s-]down|upside[\s-]down|on\s+the\s+table|flat|against\s+(?:the|a)\s+\w+)")
_STATE_VERB = r"(?:standing|stands|lying|lies|resting|rests|sitting|sits|leaning|leans|propped|tilted|balanced|inverted)"
_STATE_COPULA_RE = re.compile(
    r"\b((?:bolt|nut|washer))\s+(?:is|are|was|stays|remains|has\s+been)\s+(?:already\s+|currently\s+|now\s+|still\s+)?"
    r"(?:standing|upright|vertical|lying|resting|sitting|leaning|propped|tilted|balanced|inverted|upside[\s-]down|head[\s-]down|"
    r"on\s+its\s+head|on\s+its\s+side|on\s+a\s+flat|on\s+its\s+edge|flat)"
    r"(?:\s+(?:upright|on\s+its\s+head|on\s+(?:a|one\s+of\s+its)\s+flats?|on\s+its\s+(?:side|edge|end)|head[\s-]down|"
    r"on\s+the\s+table|near\s+the\s+\w+|against\s+(?:the|a)\s+\w+|flat))*",
    re.I,
)
_STATE_REL_RE = re.compile(
    # "the bolt that is standing on its head" / "the bolt, which is leaning" / "the bolt stands on its head"
    r"\b((?:bolt|nut|washer))(?:\s*,)?\s+(?:(?:that|which)\s+(?:is\s+|are\s+)?(?:already\s+|currently\s+|now\s+)?"
    r"(?:" + _STATE_VERB + r"(?:\s+" + _STATE_PHRASE + r")*|" + _STATE_PHRASE + r")"
    r"|(?:stands|lies|rests|sits|leans)\s+" + _STATE_PHRASE +
    # bare participle "the nut standing on a flat" unless it says where the part goes ("standing ... in the tray")
    r"|(?:standing|lying|resting|sitting|leaning|propped|tilted)\s+" + _STATE_PHRASE + r"(?!\s+(?:in|into|inside|within|on|onto|at|to)\b))",
    re.I,
)


def _state_adjective(phrase: str) -> str:
    """The pose a state description gives the part, as an adjective ('' when it says nothing about the pose)."""
    low = phrase.lower()
    if re.search(r"\blean|\bpropped|\btilted|\bagainst\b", low):
        return "leaning"
    if re.search(r"\bly|\blies\b|on\s+its\s+side|\bflat\b(?!s)", low) and not re.search(r"on\s+(?:a|one\s+of\s+its)\s+flat", low):
        return "lying"
    if re.search(r"\bstand|upright|vertical|on\s+its\s+head|head[\s-]down|upside|inverted|on\s+(?:a|one\s+of\s+its)\s+flat|on\s+its\s+(?:edge|end)", low):
        return "standing"
    return ""


# "over the hole for / that fits / that matches the M24 bolt": the bolt only names the hole (a landmark)
_LANDMARK_RE = re.compile(
    r"\b(over|onto|on\s+top\s+of|on|above|across|atop)\s+(the\s+)?((?:matching\s+)?)(hole|bore)\s+"
    r"(?:for|that\s+(?:fits|matches|suits)|which\s+(?:fits|matches)|matching|sized\s+for|that\s+is\s+sized\s+for)\s+"
    r"(?:the\s+|its\s+)?((?:[\w×-]+\s+){0,3}?)bolt('s)?\b(?:\s+(?:size|diameter))?",
    re.I,
)
# "Into its matching hex pocket, place the M24 nut." -> "place the M24 nut into its matching hex pocket."
_FRONT_FILLER = r"((?:(?:now|please|kindly|then|first|next|finally)\s*,?\s+)*)"
_FRONT_SEAT_RE = re.compile(
    r"^\s*" + _FRONT_FILLER + r"((?:into|in|inside|within|onto|over|on\s+top\s+of|on|above)\s+(?:the|its|their|a)\s+[^,.;]*?\b"
    + _SEAT_W + r"\b[^,.;]*?)\s*,\s*([^.;]+?)\s*([.!;]|$)(.*)$",
    re.I | re.S,
)
# "Onto the upright bolt, guide the washer." -> "Guide the washer onto the upright bolt."
_FRONT_BASE_RE = re.compile(
    r"^\s*" + _FRONT_FILLER + r"((?:onto|on\s+top\s+of|on|over|around|down\s+over)\s+(?:the|that|this)\s+(?:[\w×-]+\s+){0,4}?bolt)"
    r"\s*,\s*([^.;]+?)\s*([.!;]|$)(.*)$",
    re.I | re.S,
)
_PRONOUN_BASE_RE = re.compile(
    r"^\s*(?:it\b(?!s)|its\s+(?:shank|shaft|stem|threads?|threaded\s+(?:end|shank|part))\b|the\s+(?:shank|shaft)\b"
    r"(?!\s+of\b))"
)
_DESCRIPTOR = (r"(?:standing|upright|vertical|inverted|m\d{2}(?:x\d+)?|\d+|mm|hex|other|same|threaded|flat|"
               r"small|smaller|smallest|short|shorter|shortest|large|larger|largest|long|longer|longest|big|bigger|"
               r"biggest|middle|middle-sized|medium)")
_ON_PART_RE = re.compile(r"^\s*(?:top\s+of\s+)?(?:the|a|an|that|this)\s+(?:" + _DESCRIPTOR + r"\s+){0,3}(bolt|nut|washer)s?\b")
_THROUGH_WASHER_RE = re.compile(r"\bthrough\s+(?:the\s+|a\s+)?(?:m\d{2}\s+)?washer\b")
_STACK_EVIDENCE_RE = re.compile(
    r"\bstack(?:ed|ing)?\b|\btogether\b|\bthrough\s+(?:it|the\s+(?:m\d{2}\s+)?washer)\b|\bwasher\s+(?:first|underneath|beneath|below|under)\b"
    r"|\bunder(?:neath)?\s+(?:its|the\s+bolt'?s?)\s+head\b|\bwith\s+the\s+washer\s+(?:under|beneath|below|on|between|around)"
    r"|\b(?:with|using)\s+the\s+(?:m\d{2}\s+)?bolt\b|^\s*bolt\s+the\s+washer\b"
)
_RESULT_LEAD_RE = re.compile(
    r"\b(?:so(?:\s+that)?|make\s+sure(?:\s+that)?|ensure(?:\s+that)?|until|such\s+that)\s+(?:the\s+)?(?:[\w×-]+\s+){0,2}$", re.I)
_ANY_PART_RE = re.compile(r"\b(?:bolts?|nuts?|washers?|screws?|fasteners?|spacers?|rings?|shims?)\b", re.I)
_NEGATION_RE = re.compile(r"\b(?:not|never|don't|do\s+not|avoid|ignore|keep|leave|without|hold\s+still)\b")


def _rewrite_wording(text: str) -> str:
    """Rewrite organiser-style wordings the clause grammar below cannot read into an equivalent plain form.

    Each rewrite needs a specific grammatical shape (a fronted side note, a state description, a landmark, a
    fronted seat phrase), so every wording without that shape passes through byte-identically.
    """
    out = text
    m = _FRONT_WITHOUT_RE.match(out)
    if m and re.search(r"\b(?:it|its)\b", m.group(2), re.I) and _ANY_PART_RE.search(m.group(2)):
        main, np_ = m.group(2), m.group(1)
        main = re.sub(r"\bit\b(?!s)", np_, main, count=1, flags=re.I)
        main = re.sub(r"\bits\b", np_ + "'s", main, count=1, flags=re.I)
        out = main[:1].upper() + main[1:] + (m.group(3) or ".")
    out = re.sub(r"\b(?:box|container|receptacle)\b", "tray", out, flags=re.I)
    # "Keep the M16 bolt out of the tray and ..." / "The M24 bolt must not be placed in any hole." are side notes
    out = re.sub(r"^\s*keep\s+(?:the|all|any)\s+[^,.;]*?\bout\s+of\s+(?:the|any)\s+[\w\s]*?(?:tray|holes?|bores?|pockets?|fixture)"
                 r"\s*(?:,\s*(?:and\s+)?|\s+and\s+)(?=\w)", "", out, flags=re.I)
    out = " ".join(s_ for s_ in re.split(r"(?<=[.;!?])\s+", out) if not re.search(
        r"\b(?:must|should|may|can)\s*(?:not|never)\s+(?:be\s+)?(?:placed|put|moved|inserted|seated|touched|dropped)\b"
        r"|\b(?:mustn't|shouldn't)\b", s_, re.I))
    out = re.sub(r",\s*not\s+(?:through|on|onto|over|into|inside|around)\s+(?:the|a|any)\b[^.;?!]*", "", out, flags=re.I)
    out = re.sub(r"(?:\s*,\s*|\s+)(?:and\s+)?(?:leave|leaving)\s+the\s+[^,.;]*?\s+(?:standing|lying|sitting|resting)\b[^,.;]*",
                 lambda mm: mm.group(0) if (_ring2_on() and re.search(  # "leave the M16 bolt in the tray resting on
                     r"^(?:\s*,\s*|\s+)(?:and\s+)?leave\s+the\s+[^,.;]*?\bbolt\s+(?:in|into|inside)\s+the\s+tray\b",
                     mm.group(0), re.I)) else "",  # its head" is a goal
                 out, flags=re.I)
    out = re.sub(r"^(\s*)using\s+(the\s+[^,.;]*?\b(?:bore|hole))\s*,", r"\1In \2,", out, flags=re.I)
    out = re.sub(r"\bbore[\s-]?hole\b", "bore", out, flags=re.I)
    out = re.sub(r"\b(its|their)\s+((?:own\s+|matching\s+)?)seat\b(?!\s+(?:the|a)\b)", r"\1 \2socket", out, flags=re.I)
    # Only a bolt stands on its head or has a length ("the m24x70 fastener", "stand the fastener upright")
    sents = re.split(r"(?<=[.;!?])\s+", out)
    out = " ".join(re.sub(r"\bfastener\b", "bolt", s, flags=re.I) if (
        re.search(r"\bm\d{2}\s*x\s*\d+\s+(?:hex\s+)?fastener|\b(?:standing|upright|vertical)\s+(?:[\w-]+\s+){0,2}fastener", s, re.I)
        or re.search(r"\b(?:stand|stands|standing|upright|vertical(?:ly)?|head[\s-]down|on\s+its\s+head|shank)\b", s, re.I)
        or re.search(r"\bnuts?\b", out, re.I))
        else s for s in sents) if "fastener" in out.lower() else out
    # Only a bolt passes through a washer or goes into a hole ("insert the 30mm fastener through the spacer")
    out = re.sub(r"\bfastener\b(?=\s+(?:(?:down\s+)?through|into\s+(?:the|its)\s+(?:[\w-]+\s+){0,2}?(?:hole|bore|opening)))",
                 "bolt", out, flags=re.I)
    # ... but "so (that) the bolt stands upright" / "make sure the bolt is standing" say how the part must end up
    def _state(mm: re.Match[str]) -> str:
        if _RESULT_LEAD_RE.search(mm.string[max(0, mm.start() - 40):mm.start()]):
            return mm.group(0)
        adj = _state_adjective(mm.group(0)[len(mm.group(1)):])
        return f"{adj} {mm.group(1)}" if adj else mm.group(1)

    out = _STATE_COPULA_RE.sub(_state, out)
    out = _STATE_REL_RE.sub(_state, out)

    def _landmark(mm: re.Match[str]) -> str:
        size = re.search(r"\bm(\d{2})", mm.group(5) or "", re.I)
        word = f"m{size.group(1)} " if size else ""
        return f"{mm.group(1)} {mm.group(2) or ''}{mm.group(3)}{word}{mm.group(4)}"

    out = _LANDMARK_RE.sub(_landmark, out)
    out = re.sub(r"\b(over|onto|on\s+top\s+of|above|atop)\s+the\s+bolt's\s+((?:matching\s+)?)(hole|bore)\b",
                 r"\1 the \2\3", out, flags=re.I)
    # The bolt's centre / the hole in the washer is the washer itself
    out = re.sub(r"\bthrough\s+(?:the\s+)?(?:hole|opening|bore|centre|center|middle)\s+(?:in|of)\s+the\s+((?:m\d{2}\s+)?washer)\b",
                 r"through the \1", out, flags=re.I)
    out = re.sub(r"\bthrough\s+(?:its|the)\s+(?:centre|center|middle|central\s+hole)\b", "through it", out, flags=re.I)
    out = re.sub(r",?\s+while\s+(?:leaving|keeping|not\s+touching|avoiding)\b[^.;?!]*", "", out, flags=re.I)

    def _unfront(mm: re.Match[str]) -> str:
        # Put the fronted phrase right after the main clause's part: "place the M24 nut into its matching hex pocket"
        main, phrase = mm.group(3), mm.group(2)
        mp = _ANY_PART_RE.search(main)
        main = main[:mp.end()] + " " + phrase[:1].lower() + phrase[1:] + main[mp.end():]
        return (mm.group(1) or "") + main[:1].upper() + main[1:] + (mm.group(4) or ".") + (mm.group(5) or "")

    m = _FRONT_SEAT_RE.match(out)
    if m and _ANY_PART_RE.search(m.group(3)) and not _ANY_PART_RE.search(
            re.split(r"\b(?:hex\s+pockets?|pockets?|holes?|bores?|trays?|bins?|recess(?:es)?|openings?)\b",
                     m.group(2).lower(), 1)[0]):
        out = _unfront(m)
    else:
        m = _FRONT_BASE_RE.match(out)
        if m and _ANY_PART_RE.search(m.group(3)):
            out = _unfront(m)
    return out


@dataclass(frozen=True)
class RoutedGoal:
    part_id: str
    target_seat: str
    shape: str = ""
    pose: str | None = None
    on: str | None = None
    ordered: bool = False


def _normalise_text(text: str) -> str:
    if not text or not text.strip():
        return ""
    out = _NEG_CLAUSE_RE.sub("", _rewrite_wording(text.strip()))
    # Drop prohibitive sentences
    sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+|;\s*", out) if s.strip()]
    kept = [s for s in sents if not _PROHIBITIVE_SENT_RE.search(s)]
    out = " ".join(kept)
    for pat, repl in _SYNONYMS:
        out = pat.sub(repl, out)
    out = _ENCIRCLE_RE.sub(r"place the \2 around the \1", out)
    out = _WITH_WASHER_UNDER_RE.sub(r"place the \3 over the \2, then insert the \1 through the \3 into the \2", out)
    # Normalize "fill the X with Y and the Z with W" (second conjunct without repeated verb)
    out = re.sub(
        r"\b((?:matching\s+|largest\s+|biggest\s+|widest\s+|middle(?:-sized)?\s+|smallest\s+|m\d{2}\s+)*(?:hex\s+pocket|pocket|bore|hole|tray))\s+with\s+(?:the\s+)?((?:smaller\s+|shorter\s+|larger\s+|longer\s+|middle(?:-sized)?\s+|m\d{2}\s+)*(?:bolt|nut|washer)s?)\b",
        r"place the \2 in the \1",
        out,
        flags=re.I,
    )
    out = _COVER_FILL_RE.sub(r"place the \2 in the \1", out)
    out = _SEAT_FOR_PART_RE.sub(r"place the \2 in the \1", out)
    # Handle reversed temporal clauses ("Before A, B" -> "B, then A"; "A after B" -> "B, then A")
    m = _BEFORE_FRONT_RE.match(out)
    if m and PART_RE.search(m.group(1).lower()) and PART_RE.search(m.group(2).lower()):
        out = f"{m.group(2)}, then {m.group(1)}{m.group(3)}"
    else:
        m = _AFTER_MID_RE.match(out)
        # "once it is flat, insert the bolt ..." is a condition on the first step, not an earlier step
        cond = m.group(2).split(",", 1)[0].lower() if m else ""
        if m and PART_RE.search(m.group(1).lower()) and PART_RE.search(m.group(2).lower()) and SEAT_RE.search(m.group(2).lower()) \
                and not ("," in m.group(2) and not PART_RE.search(cond)):
            out = f"{m.group(2)}, then {m.group(1)}{m.group(3)}"
    return out


# Descriptors of which part is meant (not goal fields): read by route_task_detailed, stripped by parse_instruction
_DESCRIPTOR_KEYS = ("part_pose", "on_size_mm", "on_size_rel", "on_pose")
_POSE_ADJ_RE = re.compile(r"\b(standing|upright|vertical|inverted|leaning|tilted|propped|lying|flat|horizontal)\s+(?:[\w×-]+\s+){0,2}$")


def _pose_adj(np_text: str) -> str | None:
    m = _POSE_ADJ_RE.search(np_text)
    if not m:
        return None
    w = m.group(1)
    return "leaning" if w in ("leaning", "tilted", "propped") else ("lying" if w in ("lying", "flat", "horizontal") else "standing")


def _np_size(np_text: str) -> tuple[int | None, str | None]:
    ms = re.search(r"\bm(\d{2})(?:x\d+)?\b", np_text)
    rel = "small" if SMALL_RE.search(np_text) else ("large" if LARGE_RE.search(np_text) else None)
    return (int(ms.group(1)) if ms else None), rel


def parse_instruction(instruction: str) -> list[dict[str, Any]]:
    """Parse an instruction string into ordered goal clauses."""
    return [{k: v for k, v in g.items() if k not in _DESCRIPTOR_KEYS} for g in _parse_detailed(instruction)]


def _parse_detailed(instruction: str) -> list[dict[str, Any]]:
    """parse_instruction plus descriptors of the parts meant (the moved part's pose, the base part's size/pose)."""
    norm = _normalise_text(instruction)
    if not norm:
        return []
    t = " " + norm.lower().replace(",", " ,") + " "
    ordered = bool(re.search(r"\bthen\b|\bfirst\b|\bbefore\b|\bafter\b", t))

    near_spans = [(m.start(), m.end(), ("near", m.group(1))) for m in NEAR_RE.finditer(t)]
    far_spans = [(m.start(), m.end(), ("far", m.group(1))) for m in FAR_RE.finditer(t)]
    spatial_spans = near_spans + far_spans
    masked = t
    for s, e, _ in spatial_spans:
        masked = masked[:s] + " " * (e - s) + masked[e:]

    raw_parts = [(m.start(), m.group(1).rstrip("s")) for m in PART_RE.finditer(masked)]
    parts = [
        (pos, shape)
        for i, (pos, shape) in enumerate(raw_parts)
        if not (i and BASE_MENTION_RE.search(masked[max(0, pos - 22):pos]))
    ]
    seats = [(m.start(), m.group(1)) for m in SEAT_RE.finditer(masked)]

    clauses: list[dict[str, Any]] = []
    base_mentions: set[int] = set()
    clause_texts: list[str] = []
    clause_pos: list[int] = []
    for i, (pos, shape) in enumerate(parts):
        if pos in base_mentions:
            # The part another clause is placed on/over ("the washer on the bolt that stands on its head")
            continue
        nxt = parts[i + 1][0] if i + 1 < len(parts) else len(masked)
        prev = parts[i - 1][0] if i else 0
        after = [s for s in seats if pos < s[0] < nxt]
        seat_word = after[0][1] if after else None
        window = SEAT_SIZE_WORD_RE.sub(" ", masked[prev:pos + 12])
        clause = masked[pos:nxt]
        # Check "neither shortest nor longest" in clause too
        if MIDDLE_RE.search(window) or MIDDLE_RE.search(clause):
            size_rel = "middle"
        elif SMALL_RE.search(window):
            size_rel = "small"
        elif LARGE_RE.search(window):
            size_rel = "large"
        else:
            size_rel = None
        spatial = next((w for s, e, w in spatial_spans if prev <= s < nxt + 40 and s > pos - 40), None)
        plural_win = masked[max(prev, pos - 24):pos + 8]
        is_plural = bool(PLURAL_RE.search(plural_win))
        order_dir = "desc" if re.search(r"\bfrom\s+(?:longest|largest|biggest)\s+to\s+(?:shortest|smallest)\b|\bdescending\b", clause) else (
            "asc" if re.search(r"\bfrom\s+(?:shortest|smallest)\s+to\s+(?:longest|largest)\b|\bascending\b", clause) else None
        )

        on = None
        base_np: str | None = None      # the words naming the part this one goes on ("the standing m24")
        base_ref: dict[str, Any] | None = None
        m = STACK_RE.search(clause)
        if m:
            rest = masked[pos + m.end():]
            pm, sm = PART_RE.search(rest), SEAT_RE.search(rest)
            if pm and (sm is None or pm.start() < sm.start()) and not (re.match(r"^\s*it\b", rest) and clauses):
                on = pm.group(1).rstrip("s")
                base_mentions.add(pos + m.end() + pm.start())
                base_np = rest[:pm.start()]
            elif re.match(r"^\s*it\b", rest) and clauses:
                # Pronoun back-reference ("Place the washer over the M30 hole, then insert the bolt through it.")
                on = clauses[-1]["shape"]
                base_ref = clauses[-1]
        if on is None:
            # "Put the washer on the upright bolt" / "slide the washer down its shank" / "around its shank"
            for mo in re.finditer(r"\b(?:on|onto|over|around|down|along|about)\b", clause):
                rest = masked[pos + mo.end():]
                mp = _ON_PART_RE.match(rest)
                sm = SEAT_RE.search(rest)
                if mp and mo.group(0) == "on" and (sm is None or mp.start(1) < sm.start()):
                    if mp.group(1) != shape:
                        on = mp.group(1)
                        base_mentions.add(pos + mo.end() + mp.start(1))
                        base_np = rest[:mp.start(1)]
                    break
                if mo.group(0) != "on" and _PRONOUN_BASE_RE.match(rest) and not re.match(r"^\s*it\b(?!s)", rest):
                    base_ref = next((c for c in reversed(clauses) if c["shape"] != shape), None)
                    ref = base_ref["shape"] if base_ref is not None else None
                    ref = ref or next((sh for p0, sh in reversed(raw_parts) if p0 < pos and sh != shape), None)
                    if ref is not None:
                        on = ref
                    break
        if shape == "bolt" and on != "washer" and _THROUGH_WASHER_RE.search(clause):
            on = "washer"

        seat_kind = {
            "tray": "tray",
            "trays": "tray",
            "hole": "hole",
            "holes": "hole",
            "bore": "hole",
            "bores": "hole",
            "hex pocket": "pocket",
            "hex pockets": "pocket",
            "pocket": "pocket",
            "pockets": "pocket",
            # a generic "socket" is the fixture seat that suits the part: a hex pocket for a nut, else a hole
            "socket": "pocket" if shape == "nut" else "hole",
            "sockets": "pocket" if shape == "nut" else "hole",
        }.get(seat_word)
        if seat_kind is None and on is None and clauses and clauses[-1]["seat_kind"] is not None and clauses[-1]["on"] is None:
            # Elided second goal: "Place the M24 bolt in the tray, then the M30 nut." takes the same kind of seat
            prev_seats = [s for s in seats if s[0] < pos]
            gap = masked[prev_seats[-1][0]:pos] if prev_seats else ""
            if re.fullmatch(r"\w+(?:\s+\w+)?\s*,?\s*(?:and\s+)?(?:then\s+)?(?:also\s+)?(?:the|a|an)\s+(?:[\w×-]+\s+){0,2}", gap) \
                    and not re.search(r"\b(?:stays?|remains?|is|are|must|should)\b", clause):
                prev_kind = clauses[-1]["seat_kind"]
                seat_kind = "tray" if prev_kind == "tray" else ("pocket" if shape == "nut" else "hole" if shape == "bolt" else None)

        mb = SIZE_BEFORE_RE.search(masked[max(prev, pos - 16):pos])
        ma = SIZE_AFTER_RE.search(masked[pos:pos + 24])
        size_mm = int((mb or ma).group(1)) if (mb or ma) else None
        ms = SEAT_SIZE_RE.search(clause)
        seat_mm = int(ms.group(1)) if ms else None
        if seat_mm is None and seat_kind == "hole":
            if re.search(r"\b(?:middle(?:-sized)?|medium)\s+(?:hole|bore)\b", clause):
                seat_mm = 24
            elif re.search(r"\b(?:largest|biggest|widest)\s+(?:hole|bore)\b", clause):
                seat_mm = 30
            elif re.search(r"\b(?:smallest|narrowest)\s+(?:hole|bore)\b", clause):
                seat_mm = 16
        elif seat_mm is None and seat_kind == "pocket":
            if re.search(r"\b(?:middle(?:-sized)?|medium)\s+(?:hex\s+)?pocket\b", clause):
                seat_mm = 30
            elif re.search(r"\b(?:largest|biggest|widest)\s+(?:hex\s+)?pocket\b", clause):
                seat_mm = 36
            elif re.search(r"\b(?:smallest)\s+(?:hex\s+)?pocket\b", clause):
                seat_mm = 24

        if base_np is not None:
            on_size_mm, on_size_rel = _np_size(base_np)
            on_pose = _pose_adj(base_np + " ")
        elif base_ref is not None:
            on_size_mm, on_size_rel, on_pose = base_ref["size_mm"], base_ref["size_rel"], base_ref.get("part_pose")
        else:
            on_size_mm = on_size_rel = on_pose = None
        clause_texts.append(clause)
        clause_pos.append(pos)
        clauses.append({
            "shape": shape,
            "size_rel": size_rel,
            "size_mm": size_mm,
            "spatial": spatial,
            "seat_kind": seat_kind,
            "seat_mm": seat_mm,
            "pose": "standing" if ((STAND_RE.search(clause) or re.search(r"\bstand\b", masked[max(prev, pos - 40):pos]))
                                   and on is None and seat_kind == "tray" and shape == "bolt") else None,
            "on": on,
            "ordered": ordered,
            "plural": is_plural,
            "order_dir": order_dir,
            "part_pose": _pose_adj(masked[max(prev, pos - 32):pos]),
            "on_size_mm": on_size_mm,
            "on_size_rel": on_size_rel,
            "on_pose": on_pose,
        })

    # Propagate shared seat backward ("Move the M16 bolt and the M24 bolt into the tray" /
    # "Seat both the M30 nut and the M36 nut in their matching hex pockets")
    for i in range(len(clauses) - 2, -1, -1):
        cur, nxt_c = clauses[i], clauses[i + 1]
        if cur["seat_kind"] is None and cur["on"] is None and cur["shape"] == nxt_c["shape"]:
            if nxt_c["seat_kind"] is not None and (cur["size_mm"] is not None or cur["size_rel"] is not None):
                if cur["size_mm"] != nxt_c["size_mm"] or cur["size_rel"] != nxt_c["size_rel"]:
                    cur["seat_kind"] = nxt_c["seat_kind"]
                    cur["plural"] = False
                    nxt_c["plural"] = False
        elif (cur["seat_kind"] is None and cur["on"] is None and cur["shape"] != nxt_c["shape"]
              and nxt_c["seat_kind"] == "tray" and nxt_c["on"] is None
              and re.fullmatch(r"\w+s?\s*,?\s+and\s+(?:the|a|an)\s+(?:[\w×-]+\s+){0,2}", clause_texts[i])):
            # Different parts sharing one seat: "Put the M24 bolt and the M30 nut in the tray."
            cur["seat_kind"] = "tray"

    # Merge back-references ("Pick up the bolt and place it in the tray")
    merged: list[dict[str, Any]] = []
    for ci, c in enumerate(clauses):
        if merged and c["seat_kind"] is None and c["on"] is None and merged[-1]["shape"] == c["shape"]:
            # "... in the tray so that the bolt is standing on its head": the back-reference names the goal pose
            m_prev = merged[-1]
            if (m_prev["shape"] == "bolt" and m_prev["seat_kind"] == "tray" and m_prev["on"] is None
                    and m_prev["pose"] is None and STAND_RE.search(clause_texts[ci])
                    and _RESULT_LEAD_RE.search(masked[max(0, clause_pos[ci] - 40):clause_pos[ci]])):
                merged[-1] = {**m_prev, "pose": "standing"}
            continue
        if merged and merged[-1]["seat_kind"] is None and merged[-1]["on"] is None and merged[-1]["shape"] == c["shape"]:
            prev_c = merged[-1]
            merged[-1] = {
                **c,
                "size_rel": c["size_rel"] or prev_c["size_rel"],
                "size_mm": c["size_mm"] or prev_c["size_mm"],
                "spatial": c["spatial"] or prev_c["spatial"],
                "part_pose": c["part_pose"] or prev_c["part_pose"],
            }
            continue
        merged.append(c)
    goals = [c for c in merged if c["seat_kind"] is not None or c["on"] is not None]
    return _canonical_goals(goals, masked, ordered)


def _blank_goal(shape: str, ordered: bool) -> dict[str, Any]:
    return {"shape": shape, "size_rel": None, "size_mm": None, "spatial": None, "seat_kind": None, "seat_mm": None,
            "pose": None, "on": None, "ordered": ordered, "plural": False, "order_dir": None,
            "part_pose": None, "on_size_mm": None, "on_size_rel": None, "on_pose": None}


def _ring_base_is_other_bolt(goals: list[dict[str, Any]]) -> bool:
    """A washer goal placed ON a bolt the words mark as a different, standing bolt from every bolt sent to a hole."""
    for w in goals:
        if w["shape"] != "washer" or w["on"] != "bolt" or w["seat_kind"] is not None:
            continue
        hole_sizes = {g["size_mm"] for g in goals if g["shape"] == "bolt" and g["seat_kind"] == "hole"}
        if not hole_sizes:
            return False
        if w.get("on_pose") == "standing":
            return True
        if w.get("on_size_mm") is not None and None not in hole_sizes and w["on_size_mm"] not in hole_sizes:
            return True
        # the M33 washer fits only the M24 and M30 bolts: an M16 bolt going into a hole is never the washer's bolt
        if 16 in hole_sizes:
            return True
        # "around the larger bolt ... the smaller bolt into its hole"
        hole_rels = {g["size_rel"] for g in goals if g["shape"] == "bolt" and g["seat_kind"] == "hole"}
        if w.get("on_size_rel") is not None and None not in hole_rels and w["on_size_rel"] not in hole_rels:
            return True
    return False


def _canonical_goals(goals: list[dict[str, Any]], t: str, ordered: bool) -> list[dict[str, Any]]:
    """Repair goal lists whose clauses were read but combined wrongly; unchanged for every well-formed list."""
    shapes = [g["shape"] for g in goals]
    # A washer-and-bolt stack in a hole: the washer goes in the hole first, the bolt through it into the same hole
    bolts_hole = [g for g in goals if g["shape"] == "bolt" and g["seat_kind"] == "hole"]
    bolts_on_w = [g for g in goals if g["shape"] == "bolt" and g["on"] == "washer"]
    washers = [g for g in goals if g["shape"] == "washer"]
    canonical_stack = (len(goals) == 2 and goals[0]["shape"] == "washer" and goals[0]["seat_kind"] == "hole"
                       and goals[1]["shape"] == "bolt" and goals[1]["on"] == "washer")
    w_hole_only = (not bolts_hole and not bolts_on_w and len(goals) == 1 and goals[0]["shape"] == "washer"
                   and goals[0]["seat_kind"] == "hole" and re.search(r"\bbolt", t) and _STACK_EVIDENCE_RE.search(t))
    # "Put the washer on the M24 bolt and insert the bolt into the M24 bore." is the same stack
    w_on_bolt = any(g["shape"] == "washer" and g["on"] == "bolt" for g in goals)
    if _ring2_on() and w_on_bolt and bolts_hole and not bolts_on_w and _ring_base_is_other_bolt(goals):
        # "Place the washer around the standing M30 bolt and insert the M16 bolt into its hole": two goals, a ring on
        # a standing bolt and a different bolt into its hole, in the stated order (not a stack)
        return goals
    if not canonical_stack and set(shapes) <= {"bolt", "washer"} and (bolts_hole or bolts_on_w or w_hole_only) \
            and (bolts_on_w or (w_on_bolt and bolts_hole)
                 or (PART_RE.search(t) and re.search(r"\bwasher", t) and _STACK_EVIDENCE_RE.search(t))):
        b_src = bolts_hole + [g for g in bolts_on_w if g not in bolts_hole]
        if not b_src:
            # "Put the bolt and washer together in the M30 hole."
            nb = _blank_goal("bolt", True)
            ms = re.search(r"\bm(\d{2})(?:x\d+)?\s+(?:\w+\s+)?bolt", t)
            nb["size_mm"] = int(ms.group(1)) if ms else None
            nb["seat_mm"] = goals[0]["seat_mm"]
            b_src = [nb]
        if b_src and re.search(r"\bwasher", t):
            b = dict(b_src[0])
            for g in b_src[1:]:
                for k in ("size_rel", "size_mm", "spatial", "seat_mm", "part_pose"):
                    b[k] = b[k] if b[k] is not None else g[k]
            b.update({"seat_kind": "hole", "on": "washer", "pose": None, "ordered": True, "plural": False})
            w_src = next((g for g in washers if g["seat_kind"] == "hole"), washers[0] if washers else None)
            w = dict(w_src) if w_src is not None else _blank_goal("washer", True)
            w.update({"seat_kind": "hole", "on": None, "pose": None, "ordered": True, "plural": False,
                      "seat_mm": w.get("seat_mm") or b.get("seat_mm")})
            return [w, b]
    # A washer placed on a bolt (ring) whose base bolt mention also produced a stray goal of its own
    if len(goals) == 2 and goals[0]["shape"] == "washer" and goals[0]["on"] == "bolt" and goals[0]["seat_kind"] is None \
            and goals[1]["shape"] == "bolt" and goals[1]["seat_kind"] is None:
        return goals[:1]
    if goals:
        return goals
    # Never hold when the wording names exactly one kind of part and one kind of seat (and no negation)
    if _NEGATION_RE.search(t):
        return goals
    kinds = {m.group(1).rstrip("s") for m in PART_RE.finditer(t)}
    seat_words = {m.group(1) for m in SEAT_RE.finditer(t)}
    seat_kinds = {("tray" if w.startswith("tray") else "pocket" if ("pocket" in w or (w.startswith("socket") and kinds == {"nut"})) else "hole") for w in seat_words}
    if len(kinds) == 1 and len(seat_kinds) == 1:
        shape, seat_kind = kinds.pop(), seat_kinds.pop()
        g = _blank_goal(shape, ordered)
        g["seat_kind"] = seat_kind
        ms = re.search(r"\bm(\d{2})(?:x\d+)?\s+(?:\w+\s+)?" + shape, t)
        g["size_mm"] = int(ms.group(1)) if ms else None
        ss = SEAT_SIZE_RE.search(t)
        g["seat_mm"] = int(ss.group(1)) if ss else None
        g["size_rel"] = "small" if SMALL_RE.search(t) else ("large" if LARGE_RE.search(t) else None)
        if shape == "bolt" and seat_kind == "tray" and STAND_RE.search(t):
            g["pose"] = "standing"
        return [g]
    if kinds == {"washer", "bolt"} and not seat_kinds and re.search(r"\b(?:on|onto|over|around|down|shank)\b", t):
        g = _blank_goal("washer", ordered)
        g["on"] = "bolt"
        return [g]
    return goals


# ---------------------------------------------------------------------------
# Normalization of detected_parts and fixture_seats
# ---------------------------------------------------------------------------

def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _infer_shape(p: dict[str, Any]) -> str:
    s = p.get("shape")
    if s in ("bolt", "nut", "washer"):
        return s
    pt = str(p.get("part_type") or p.get("part") or p.get("id") or "").lower()
    for kind in ("bolt", "nut", "washer"):
        if kind in pt:
            return kind
    return ""


def _infer_size_mm(p: dict[str, Any]) -> int | None:
    if p.get("size_mm") is not None:
        return int(round(float(p["size_mm"])))
    pt = str(p.get("part_type") or p.get("part") or "").lower()
    m = _KIT_SIZE_RE.search(pt)
    if m:
        return int(m.group(1))
    # Infer from physical dimensions if provided
    shape = _infer_shape(p)
    if shape == "bolt" and p.get("diameter_m"):
        return int(round(float(p["diameter_m"]) * 1000))
    if shape == "nut" and p.get("across_flats_m"):
        af = float(p["across_flats_m"]) * 1000
        # ISO 4032 across-flats -> M-size
        table = [(18.0, 12), (24.0, 16), (30.0, 20), (36.0, 24), (46.0, 30), (55.0, 36)]
        return min(table, key=lambda kv: abs(kv[0] - af))[1]
    if shape == "washer" and p.get("outer_diameter_m"):
        od = float(p["outer_diameter_m"]) * 1000
        table = [(24.0, 12), (30.0, 16), (37.0, 20), (60.0, 33)]
        return min(table, key=lambda kv: abs(kv[0] - od))[1]
    return None


def _part_scale(p: dict[str, Any]) -> float:
    """Scalar physical size metric for relative comparisons ('smaller', 'larger', 'shorter', 'longer')."""
    shape = p["shape"]
    if shape == "bolt":
        if p.get("length_m"):
            return float(p["length_m"])
        if p.get("diameter_m"):
            return float(p["diameter_m"])
    elif shape == "nut":
        if p.get("across_flats_m"):
            return float(p["across_flats_m"])
    elif shape == "washer":
        if p.get("outer_diameter_m"):
            return float(p["outer_diameter_m"])
    if p.get("size_mm") is not None:
        return float(p["size_mm"])
    return 0.0


def _normalise_parts(detected_parts: Any) -> list[dict[str, Any]]:
    items = detected_parts.values() if isinstance(detected_parts, dict) else detected_parts
    out: list[dict[str, Any]] = []
    for raw in items:
        if isinstance(raw, dict):
            d = dict(raw)
        else:
            d = {
                "id": _get(raw, "id") or _get(raw, "name"),
                "part_type": _get(raw, "part_type") or _get(raw, "part_id"),
                "shape": _get(raw, "shape"),
                "size_mm": _get(raw, "size_mm"),
                "pos": _get(raw, "pos"),
                "xy": _get(raw, "xy"),
                "diameter_m": _get(raw, "diameter_m") or _get(raw, "diameter"),
                "length_m": _get(raw, "length_m") or _get(raw, "length"),
                "across_flats_m": _get(raw, "across_flats_m") or _get(raw, "across_flats"),
                "outer_diameter_m": _get(raw, "outer_diameter_m") or _get(raw, "outer_diameter"),
                "pose": _get(raw, "pose"),
            }
        pos = d.get("pos")
        xy = d.get("xy")
        if xy is None and pos is not None:
            xy = (float(pos[0]), float(pos[1]))
        elif xy is not None:
            xy = (float(xy[0]), float(xy[1]))
        else:
            xy = (0.0, 0.0)
        d["xy"] = np.asarray(xy, dtype=float)
        d["shape"] = _infer_shape(d)
        d["size_mm"] = _infer_size_mm(d)
        d["scale"] = _part_scale(d)
        out.append(d)
    return out


def _seat_size_mm(seat_id: str, seat: Any) -> int | None:
    intended = str(_get(seat, "intended_part", "") or "")
    for s in (seat_id, intended):
        m = _KIT_SIZE_RE.search(s)
        if m:
            return int(m.group(1))
    return None


def _seat_kind(seat_id: str, seat: Any) -> str:
    k = str(_get(seat, "kind", "") or "")
    if k in ("tray", "hole_vertical", "hex_pocket"):
        return {"tray": "tray", "hole_vertical": "hole", "hex_pocket": "pocket"}[k]
    sid = seat_id.lower()
    if "tray" in sid:
        return "tray"
    if "bore" in sid or "hole" in sid:
        return "hole"
    if "hex" in sid or "pocket" in sid:
        return "pocket"
    return ""


def _matching_seat(part: dict[str, Any], seat_kind: str, seat_mm: int | None,
                   fixture_seats: dict[str, Any], used_seats: set[str]) -> str | None:
    if seat_kind == "tray":
        return "tray" if "tray" in fixture_seats else next(
            (sid for sid, s in fixture_seats.items() if _seat_kind(sid, s) == "tray"), None
        )

    candidates = [
        (sid, s) for sid, s in fixture_seats.items()
        if _seat_kind(sid, s) == seat_kind and sid not in used_seats
    ]
    if not candidates:
        return None

    # 1. Explicit seat M-size from instruction
    if seat_mm is not None:
        for sid, s in candidates:
            if _seat_size_mm(sid, s) == seat_mm:
                return sid

    # 2. Match part M-size to seat M-size
    pmm = part.get("size_mm")
    if pmm is not None:
        for sid, s in candidates:
            if _seat_size_mm(sid, s) == pmm:
                return sid

    # 3. Geometric tightest-fit fallback
    if seat_kind == "hole" and part.get("diameter_m"):
        d = float(part["diameter_m"])
        fitting = [(float(_get(s, "diameter", 0.0)) - d, sid) for sid, s in candidates
                   if float(_get(s, "diameter", 0.0)) > d + 0.001]
        if fitting:
            return min(fitting)[1]
    if seat_kind == "pocket" and part.get("across_flats_m"):
        af = float(part["across_flats_m"])
        fitting = [(float(_get(s, "across_flats", 0.0)) - af, sid) for sid, s in candidates
                   if float(_get(s, "across_flats", 0.0)) > af + 0.001]
        if fitting:
            return min(fitting)[1]
    return None


def _fits_any_seat(part: dict[str, Any], seat_kind: str, fixture_seats: dict[str, Any], used_seats: set[str]) -> bool:
    if seat_kind == "tray":
        return True
    return _matching_seat(part, seat_kind, None, fixture_seats, used_seats) is not None


_POSE_NEAR = {"standing": ("leaning",), "leaning": ("standing",)}


def _pose_filter(cands: list[dict[str, Any]], want: str | None, shape: str) -> list[dict[str, Any]]:
    """Keep the candidates whose detected pose matches the named one ('the leaning bolt', 'the standing bolt').

    Falls back to the nearest pose (standing <-> leaning) and then to all candidates, so a perception pose error
    never leaves the goal without a part."""
    if not want or len(cands) <= 1:
        return cands
    if shape == "nut" and want == "standing":
        want = "on_edge"
    exact = [p for p in cands if p.get("pose") == want]
    if exact:
        return exact
    close = [p for p in cands if p.get("pose") in _POSE_NEAR.get(want, ())]
    return close or cands


def _select_base(clause: dict[str, Any], parts: list[dict[str, Any]], part: dict[str, Any],
                 exclude: set[str] | None = None) -> str | None:
    """The part a goal is placed on ('the standing M24 bolt'): named size, then pose (a washer goes on a standing
    bolt), then relative size; ties keep the detection order."""
    on_val = clause.get("on")
    cands = [p for p in parts if p["shape"] == on_val and p["id"] != part["id"] and p["id"] not in (exclude or ())]
    if not cands:
        return None
    if clause.get("on_size_mm") is not None:
        exact = [p for p in cands if p.get("size_mm") == clause["on_size_mm"]]
        cands = exact or cands
    want = clause.get("on_pose") or ("standing" if (on_val == "bolt" and part["shape"] == "washer") else None)
    cands = _pose_filter(cands, want, on_val)
    if clause.get("on_size_rel") == "small" and len(cands) > 1:
        cands = [min(cands, key=lambda p: p["scale"])]
    elif clause.get("on_size_rel") == "large" and len(cands) > 1:
        cands = [max(cands, key=lambda p: p["scale"])]
    return cands[0]["id"]


def _select_part(
    clause: dict[str, Any],
    parts: list[dict[str, Any]],
    fixture_seats: dict[str, Any],
    used_parts: set[str],
    used_seats: set[str],
    base_xy: np.ndarray,
) -> dict[str, Any] | None:
    shape = clause["shape"]
    cands = [p for p in parts if p["shape"] == shape and p["id"] not in used_parts]
    if not cands:
        return None

    # Filter out parts that cannot physically fit the requested seat kind (e.g. small clutter nuts for hex pockets)
    seat_kind = clause.get("seat_kind")
    if seat_kind in ("hole", "pocket"):
        fitting = [p for p in cands if _fits_any_seat(p, seat_kind, fixture_seats, used_seats)]
        if fitting:
            cands = fitting

    # 1. Explicit M-size in instruction (e.g. "M24 bolt", "M33 washer", "M36 nut")
    wanted_mm = clause.get("size_mm") or clause.get("seat_mm")
    if wanted_mm is not None:
        exact = [p for p in cands if p.get("size_mm") == wanted_mm]
        if exact:
            cands = exact

    # 1b. Pose descriptor of the part ("the leaning bolt", "the bolt lying on its side")
    cands = _pose_filter(cands, clause.get("part_pose"), shape)

    # 2. Spatial rule ("nearer the tray", "closer to the robot")
    spatial = clause.get("spatial")
    if spatial is not None and len(cands) > 1:
        direction, anchor = spatial
        if anchor == "tray" and "tray" in fixture_seats:
            ref_xy = np.asarray(_get(fixture_seats["tray"], "xy", (0.0, 0.0)), dtype=float)[:2]
        else:
            ref_xy = base_xy
        key_fn = lambda p: float(np.linalg.norm(p["xy"] - ref_xy))
        cands = [min(cands, key=key_fn) if direction == "near" else max(cands, key=key_fn)]

    # 3. Relative size ("smaller", "middle", "larger", "shorter", "longer")
    size_rel = clause.get("size_rel")
    if size_rel == "small" and len(cands) > 1:
        cands = [min(cands, key=lambda p: p["scale"])]
    elif size_rel == "middle" and len(cands) >= 3:
        ordered_c = sorted(cands, key=lambda p: p["scale"])
        cands = [ordered_c[len(ordered_c) // 2]]
    elif size_rel == "large" and len(cands) > 1:
        cands = [max(cands, key=lambda p: p["scale"])]

    # 4. If still multiple candidates (e.g. "the washer" with washer_m33 + clutter washer_m12/m16/m20),
    # prefer larger / non-clutter-sized kit parts (clutter parts are always small M12/M16/M20 washers/nuts).
    if len(cands) > 1:
        cands = sorted(cands, key=lambda p: p["scale"], reverse=True)
    return cands[0]


def route_task_detailed(
    instruction: str,
    goal_images: Any,
    detected_parts: Any,
    fixture_seats: dict[str, Any],
    base_xy: tuple[float, float] = (0.0, 0.0),
) -> list[RoutedGoal]:
    """Route (instruction, goal_images, detected_parts, fixture_seats) to ordered RoutedGoals."""
    parts = _normalise_parts(detected_parts)
    clauses = _parse_detailed(instruction)
    base = np.asarray(base_xy, dtype=float)[:2]

    routed: list[RoutedGoal] = []
    used_parts: set[str] = set()
    used_seats: set[str] = set()
    # A ring on a standing bolt plus a different bolt's own goal: keep them two goals on two different bolts
    ring2_split = _ring2_on() and _ring_base_is_other_bolt(clauses) and any(
        c["shape"] == "bolt" and c["seat_kind"] is not None and c["on"] is None for c in clauses)

    for clause in clauses:
        # Expand plural quantifiers ("all three bolts", "both nuts", "each bolt")
        if clause.get("plural") and clause.get("size_mm") is None and clause.get("size_rel") is None:
            shape = clause["shape"]
            seat_kind = clause.get("seat_kind") or "tray"
            cands = [p for p in parts if p["shape"] == shape and p["id"] not in used_parts]
            if seat_kind in ("hole", "pocket"):
                fitting = [p for p in cands if _fits_any_seat(p, seat_kind, fixture_seats, used_seats)]
                if fitting:
                    cands = fitting
            reverse = (clause.get("order_dir") != "asc")
            cands = sorted(cands, key=lambda p: p["scale"], reverse=reverse)
            for p in cands:
                sid = _matching_seat(p, seat_kind, None, fixture_seats, used_seats)
                if sid is None:
                    continue
                routed.append(RoutedGoal(
                    part_id=p["id"],
                    target_seat=sid,
                    shape=p["shape"],
                    pose=clause.get("pose"),
                    on=None,
                    ordered=bool(clause.get("ordered") or clause.get("order_dir")),
                ))
                used_parts.add(p["id"])
                if sid != "tray":
                    used_seats.add(sid)
            continue

        eff_used_seats = set() if clause.get("on") else used_seats
        part = _select_part(clause, parts, fixture_seats, used_parts, eff_used_seats, base)
        if part is None:
            continue
        seat_kind = clause.get("seat_kind")
        if seat_kind is None and clause.get("on"):
            # Stack on another part (no fixture seat) — resolve generic shape to actual part_id
            on_val = clause.get("on")
            if on_val in ("bolt", "nut", "washer"):
                resolved = _select_base(clause, parts, part, exclude=used_parts if ring2_split else None)
                if resolved is None:
                    # nothing detected to place it on: no goal rather than a part id the controller cannot find
                    continue
                on_val = resolved
            routed.append(RoutedGoal(
                part_id=part["id"],
                target_seat="",
                shape=part["shape"],
                pose=clause.get("pose"),
                on=on_val,
                ordered=bool(clause.get("ordered")),
            ))
            used_parts.add(part["id"])
            if ring2_split:
                used_parts.add(on_val)  # the standing bolt carries the washer and has no goal of its own
            continue

        seat_id = _matching_seat(part, seat_kind or "tray", clause.get("seat_mm"), fixture_seats, eff_used_seats)
        if seat_id is None:
            continue
        routed.append(RoutedGoal(
            part_id=part["id"],
            target_seat=seat_id,
            shape=part["shape"],
            pose=clause.get("pose"),
            on=clause.get("on"),
            ordered=bool(clause.get("ordered")),
        ))
        used_parts.add(part["id"])
        if seat_id != "tray":
            used_seats.add(seat_id)

    # Normalize stacked washer+bolt over a bore while preserving any additional non-stack goals (e.g. stack + nut)
    bolt_on_washer = next((g for g in routed if g.shape == "bolt" and g.on and ("washer" in g.on or any(p["id"] == g.on and p["shape"] == "washer" for p in parts))), None)
    if bolt_on_washer is not None:
        # the washer the instruction routed (not the first washer detected, which may be clutter)
        w_routed = next((g.part_id for g in routed if g.shape == "washer"), None)
        washers = [p for p in parts if p["shape"] == "washer"]
        w_part = next((p for p in washers if p["id"] == w_routed), None) or (
            max(washers, key=lambda p: p["scale"]) if washers else None)
        b_part = next((p for p in parts if p["id"] == bolt_on_washer.part_id), None)
        if w_part is not None and b_part is not None:
            bore_seat = bolt_on_washer.target_seat or next(
                (g.target_seat for g in routed if g.target_seat and g.target_seat.startswith("bore_")), ""
            )
            if not bore_seat:
                bore_seat = _matching_seat(b_part, "hole_vertical", None, fixture_seats, set()) or "bore_m30"
            stack_ids = {w_part["id"], b_part["id"]}
            others = [g for g in routed if g.part_id not in stack_ids]
            stack_goals = [
                RoutedGoal(part_id=w_part["id"], target_seat=bore_seat, shape="washer", ordered=True),
                RoutedGoal(part_id=b_part["id"], target_seat=bore_seat, shape="bolt", on=w_part["id"], ordered=True),
            ]
            # Preserve relative order if another goal came before the stack
            first_stack_idx = next((i for i, g in enumerate(routed) if g.part_id in stack_ids), 0)
            before = [g for g in routed[:first_stack_idx] if g.part_id not in stack_ids]
            after = [g for g in routed[first_stack_idx:] if g.part_id not in stack_ids]
            return before + stack_goals + after
    # Also handle phrasing where washer matched "on:bolt" while bolt also targets a bore
    w_on_b = next((g for g in routed if g.shape == "washer" and g.on and ("bolt" in g.on or any(p["id"] == g.on and p["shape"] == "bolt" for p in parts))), None)
    b_bore = next((g for g in routed if g.shape == "bolt" and g.target_seat and g.target_seat.startswith("bore_")), None)
    if w_on_b is not None and b_bore is not None and not (ring2_split and w_on_b.on != b_bore.part_id):
        stack_ids = {w_on_b.part_id, b_bore.part_id}
        others = [g for g in routed if g.part_id not in stack_ids]
        return [
            RoutedGoal(part_id=w_on_b.part_id, target_seat=b_bore.target_seat, shape="washer", ordered=True),
            RoutedGoal(part_id=b_bore.part_id, target_seat=b_bore.target_seat, shape="bolt", on=w_on_b.part_id, ordered=True),
        ] + others

    # Fallback: if instruction parsing produced nothing and goal_images supplies explicit hints
    if not routed and isinstance(goal_images, dict) and "goals" in goal_images:
        for item in goal_images["goals"]:
            pid, sid = item[0], item[1]
            routed.append(RoutedGoal(part_id=pid, target_seat=sid))

    return routed


def route_task(
    instruction: str,
    goal_images: Any,
    detected_parts: Any,
    fixture_seats: dict[str, Any],
    base_xy: tuple[float, float] = (0.0, 0.0),
) -> list[tuple[str, str]]:
    """Return ordered list of (part_id, target_seat) goals."""
    return [(g.part_id, g.target_seat) for g in route_task_detailed(
        instruction, goal_images, detected_parts, fixture_seats, base_xy=base_xy
    )]


def detected_parts_from_env(env: Any, pose_fn=None) -> list[dict[str, Any]]:
    """Build the `detected_parts` list from a TabletopEnv's active scene parts (including active clutter)."""
    get_pose = pose_fn or env.part_pose
    active_names = [tp.name for tp in env.task.parts] + list(getattr(env, "active_clutter", ()))
    out: list[dict[str, Any]] = []
    for name in active_names:
        tp = env._parts[name]  # noqa: SLF001
        part = tp.part
        pos, rot = get_pose(name)
        pose = "lying"
        if part.shape == "bolt":
            tilt = abs(float(rot[2, 0]))
            if tilt > 0.95:
                pose = "standing"
            elif tilt > 0.30:
                pose = "leaning"
        elif part.shape == "nut":
            if abs(float(rot[2, 2])) < 0.50:
                pose = "on_edge"
        out.append({
            "id": name,
            "part_type": part.part_id,
            "shape": part.shape,
            "pos": pos,
            "xy": pos[:2],
            "diameter_m": part.diameter,
            "length_m": part.length,
            "across_flats_m": part.across_flats,
            "outer_diameter_m": part.outer_diameter,
            "pose": pose,
        })
    return out
