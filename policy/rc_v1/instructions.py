"""Instruction text -> ordered list of goals: which part (shape, size rule, spatial rule) goes to which seat.

Covers every phrasing in the pack's task files (engine/rc_engine/tasks/assets/tasks/*.json) and the goal
shapes the engine can express (tabletop.Goal): a part in a seat (tray, a bolt's matching hole, a nut's
matching hex pocket), a bolt standing in the tray, a washer around a standing bolt, a bolt through a washer.
Behaviour is driven by the text and the cameras only, never by the hidden task id.
"""
from __future__ import annotations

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


def _shape(word: str) -> str:
    return word.rstrip("s")


def parse_goals(text: str) -> list[dict]:
    """Ordered goals: {shape, size, near, seat, pose, on, ordered}. seat is tray|hole|pocket|None;
    `on` names a shape the part stacks on (washer over a hole, washer around a bolt), else None."""
    try:  # unseen phrasings -> the words below (screw -> bolt, bin -> tray, ...); pack wordings unchanged
        from .instruction_words import normalise
    except ImportError:  # run as a plain file (tools that load this module by path)
        normalise = None
    if normalise is not None:
        try:
            text = normalise(text)
        except Exception:
            pass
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
    seats = [(m.start(), m.group(1)) for m in SEAT_RE.finditer(masked)]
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
            pm, sm = PART_RE.search(rest), SEAT_RE.search(rest)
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
