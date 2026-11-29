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
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Vocabulary & regexes (inspired by policy/rc_v1/instructions.py + instruction_words.py)
# ---------------------------------------------------------------------------

PART_RE = re.compile(r"\b(bolts?|nuts?|washers?)\b")
SEAT_RE = re.compile(r"\b(trays?|hex pockets?|pockets?|holes?|bores?)\b")
NEAR_RE = re.compile(r"\b(?:nearer|nearest|closer|closest)\s+(?:to\s+)?the\s+(tray|robot|base)\b")
FAR_RE = re.compile(r"\b(?:farther|further|farthest|furthest)\s+(?:from\s+)?the\s+(tray|robot|base)\b")
SMALL_RE = re.compile(r"\b(small|smaller|smallest|short|shorter|shortest|thin|thinner|thinnest|little|littlest)\b")
MIDDLE_RE = re.compile(r"\b(middle(?:[\s-]sized|[\s-]length)?|mid[\s-]length|mid[\s-]sized|medium(?:[\s-]sized|[\s-]length)?|median)\b|\bneither\s+(?:the\s+)?(?:shortest|smallest|longest|largest)\s+nor\s+(?:the\s+)?(?:longest|largest|shortest|smallest)\b")
LARGE_RE = re.compile(r"\b(large|larger|largest|big|bigger|biggest|long|longer|longest|thick|thicker|thickest|widest)\b")
STAND_RE = re.compile(r"\b(stand|standing|upright|vertical(?:ly)?|upside[\s-]down|inverted|on its head|head down|head-down)\b")
STACK_RE = re.compile(r"\b(onto|over|around|through|on top of)\b")
PLURAL_RE = re.compile(r"\b(all(?:\s+(?:three|two|four|\d+))?|both|each|every)\b")
SIZE_BEFORE_RE = re.compile(r"\bm(\d{2})(?:x\d+)?\s+(?:\w+\s+)?$")
SIZE_AFTER_RE = re.compile(r"^\w+\s+m(\d{2})(?:x\d+)?\b")
SEAT_SIZE_RE = re.compile(r"\bm(\d{2})\s+(?:hex\s+)?(?:bore|hole|pocket)\b")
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
    out = _NEG_CLAUSE_RE.sub("", text.strip())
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
        if m and PART_RE.search(m.group(1).lower()) and PART_RE.search(m.group(2).lower()) and SEAT_RE.search(m.group(2).lower()):
            out = f"{m.group(2)}, then {m.group(1)}{m.group(3)}"
    return out


def parse_instruction(instruction: str) -> list[dict[str, Any]]:
    """Parse an instruction string into ordered goal clauses."""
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
    for i, (pos, shape) in enumerate(parts):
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
        m = STACK_RE.search(clause)
        if m:
            rest = masked[pos + m.end():]
            pm, sm = PART_RE.search(rest), SEAT_RE.search(rest)
            if pm and (sm is None or pm.start() < sm.start()):
                on = pm.group(1).rstrip("s")
            elif re.match(r"^\s*it\b", rest) and clauses:
                # Pronoun back-reference ("Place the washer over the M30 hole, then insert the bolt through it.")
                on = clauses[-1]["shape"]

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
        }.get(seat_word)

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

        clauses.append({
            "shape": shape,
            "size_rel": size_rel,
            "size_mm": size_mm,
            "spatial": spatial,
            "seat_kind": seat_kind,
            "seat_mm": seat_mm,
            "pose": "standing" if (STAND_RE.search(clause) and on is None and seat_kind == "tray") else None,
            "on": on,
            "ordered": ordered,
            "plural": is_plural,
            "order_dir": order_dir,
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

    # Merge back-references ("Pick up the bolt and place it in the tray")
    merged: list[dict[str, Any]] = []
    for c in clauses:
        if merged and c["seat_kind"] is None and c["on"] is None and merged[-1]["shape"] == c["shape"]:
            continue
        if merged and merged[-1]["seat_kind"] is None and merged[-1]["on"] is None and merged[-1]["shape"] == c["shape"]:
            prev_c = merged[-1]
            merged[-1] = {
                **c,
                "size_rel": c["size_rel"] or prev_c["size_rel"],
                "size_mm": c["size_mm"] or prev_c["size_mm"],
                "spatial": c["spatial"] or prev_c["spatial"],
            }
            continue
        merged.append(c)
    return [c for c in merged if c["seat_kind"] is not None or c["on"] is not None]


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
    clauses = parse_instruction(instruction)
    base = np.asarray(base_xy, dtype=float)[:2]

    routed: list[RoutedGoal] = []
    used_parts: set[str] = set()
    used_seats: set[str] = set()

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
                base_p = next((p for p in parts if p["shape"] == on_val and p["id"] != part["id"]), None)
                if base_p is not None:
                    on_val = base_p["id"]
            routed.append(RoutedGoal(
                part_id=part["id"],
                target_seat="",
                shape=part["shape"],
                pose=clause.get("pose"),
                on=on_val,
                ordered=bool(clause.get("ordered")),
            ))
            used_parts.add(part["id"])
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
        w_part = next((p for p in parts if p["shape"] == "washer"), None)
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
    if w_on_b is not None and b_bore is not None:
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
