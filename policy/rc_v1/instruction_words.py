# Copied unchanged from keanu/perception@41846a3 experiments/parser_check/instruction_words.py (keanugemini):
# rewrites unseen instruction phrasing into the vocabulary parse_goals knows; pack wordings pass through unchanged.
"""Normalise unseen robot-instruction phrasing into ref/instructions.py's vocabulary.

Audit of ref/instructions.py (read line by line, 98 lines)
==========================================================

Exact words and patterns recognised by ref/instructions.py (all matched on
lowercased text with ',' padded to ' ,'):

1. Part kinds (PART_RE, line 12):
   - Pattern: ``r"\\b(bolts?|nuts?|washers?)\\b"``
   - Recognised: bolt, bolts, nut, nuts, washer, washers (trailing 's' stripped).

2. Sizes (lines 15-16, 19-21):
   - Small (SMALL_RE, line 15): small, smaller, smallest, shorter, shortest,
     thinner, little.
   - Large (LARGE_RE, line 16): large, larger, largest, big, bigger, biggest,
     longer, longest, thicker.
   - No middle/medium size category exists.
   - Metric before part (SIZE_BEFORE_RE, line 19):
     ``r"\\bm(\\d{2})(?:x\\d+)?\\s+(?:\\w+\\s+)?$"`` searched in the 16 chars
     preceding the part word (up to one intervening word, e.g. "M24 hex bolt").
   - Metric after part (SIZE_AFTER_RE, line 20):
     ``r"^\\w+\\s+m(\\d{2})(?:x\\d+)?\\b"`` searched in the 24 chars from the part
     start (e.g. "bolt m30x100", "nut m24").
   - Metric seat size (SEAT_SIZE_RE, line 21):
     ``r"\\bm(\\d{2})\\s+(?:hex\\s+)?(?:bore|hole|pocket)\\b"`` searched in the
     clause after the part. No relative seat size (largest hole, smallest pocket)
     and no metric size placed after the seat ("bore for M24").

3. Seats and spatial selectors (lines 13-14, 61):
   - Seats (SEAT_RE, line 13): tray, hex pocket, pocket, hole, bore (singular
     only). Mapped to: tray -> tray; hole/bore -> hole; hex pocket/pocket -> pocket.
   - Seat binding (lines 46-47): strictly the first seat word AFTER the part and
     BEFORE the next part. Fronted seats ("Into the tray, ...") and shared seats
     ("...bolt and nut ... both in the tray") leave the part unseated.
   - Spatial near (NEAR_RE, line 14):
     ``r"\\b(?:nearer|nearest|closer|closest)\\s+(?:to\\s+)?the\\s+(tray|robot)\\b"``
     Masked out before seat scanning so "the tray" is not misread as a seat.
     No further/farther support.

4. Special goals (lines 17-18, 53-60, 69, 73-80):
   - Stand upright in tray (STAND_RE, line 17): stand, standing, upright,
     "on its head", "head down", "head-down". Searched ONLY in ``clause``
     (AFTER the part word) and only when ``on is None`` (line 69). Leading
     "Stand the bolt in the tray." is missed because "stand" precedes "bolt".
   - Stack preposition (STACK_RE, line 18): onto, over, around, through,
     "on top of". Bare "on" is not recognised.
   - Washer over a hole: washer followed by STACK_RE + SEAT_RE before any next
     PART_RE (gives seat="hole", on=None).
   - Washer onto a standing bolt: washer followed by STACK_RE + PART_RE ("bolt")
     before any SEAT_RE (gives on="bolt", on_mm from SIZE_BEFORE_RE on the span
     between STACK_RE and "bolt"; no relative on_size).
   - Bolt through washer: either "through the washer" (sets on="washer" via
     STACK_RE; if no seat word follows the second "washer", line 80 drops that
     base mention) or "through it" after a washer-over-hole goal (lines 73-77
     copy seat="hole", on="washer", seat_mm from the preceding washer goal).

5. Ordering words (line 32):
   - Recognised: then, first, before, after.
   - Sets boolean ``ordered=True`` only; goals are ALWAYS emitted in left-to-right
     mention order. Reversed clauses ("Before A, B." and "A after B.") are NOT
     reordered by the parser.

6. Verbs:
   - ref/instructions.py does NOT key on action verbs at all (only the pose word
     "stand"/"standing" in STAND_RE). Therefore action verbs are left untouched.

7. Negations:
   - ref/instructions.py has ZERO negation or prohibition handling. Any negated
     clause naming a part and a seat (e.g. "Do not put the M30 bolt in the tray.")
     produces a false positive goal.
   - Policy chosen here: remove ONLY negated/prohibitive clauses before synonym
     substitution so forbidden parts cannot generate false goals (and so turning
     "bin" -> "tray" or "recess" -> "pocket" inside a prohibition never creates a
     new false positive). Positive clauses in the same instruction are preserved.

Structural preservation of pack instructions
============================================
Every substitution table contains ONLY words and constructions that
ref/instructions.py does not already recognise, and every structural rewrite
fires only on non-pack syntactic forms (negations, polite wrappers, passive
modals, fronted seats, "Before A, B" / "A after/once B", "Of/Between the two",
"...and ... both in ...", two-sentence pronoun back-references, and bare
"Stand <bolt> in the tray"). Every "source": "pack" case in out/cases.json is
therefore structurally guaranteed to pass through byte-for-byte unchanged.
"""
from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Vocabulary tables (one dict per vocabulary class for quick human audit)
# ---------------------------------------------------------------------------

PART_SYNONYMS: dict[str, str] = {
    "cap screws": "bolts",
    "cap screw": "bolt",
    "hexagonal bolts": "bolts",
    "hexagonal bolt": "bolt",
    "hex bolts": "bolts",
    "hex bolt": "bolt",
    "screws": "bolts",
    "screw": "bolt",
    "fasteners": "bolts",
    "fastener": "bolt",
    "hexagonal nuts": "nuts",
    "hexagonal nut": "nut",
    "hex nuts": "nuts",
    "hex nut": "nut",
    "flat washers": "washers",
    "flat washer": "washer",
    "spacers": "washers",
    "spacer": "washer",
    "rings": "washers",
    "ring": "washer",
    "shims": "washers",
    "shim": "washer",
}

SEAT_SYNONYMS: dict[str, str] = {
    "parts tray": "tray",
    "catch tray": "tray",
    "fixture tray": "tray",
    "container": "tray",
    "bin": "tray",
    "box": "tray",
    "bore hole": "hole",
    "borehole": "hole",
    "socket": "hole",
    "opening": "hole",
    "hexagonal recess": "hex pocket",
    "hex recess": "hex pocket",
    "hexagonal pocket": "hex pocket",
    "hex seat": "hex pocket",
    "nut pocket": "pocket",
    "recess": "pocket",
}

SIZE_WORD_SYNONYMS: dict[str, str] = {
    "thinnest": "smallest",
    "narrower": "smaller",
    "narrowest": "smallest",
    "slimmer": "smaller",
    "slimmest": "smallest",
    "tinier": "smaller",
    "tiniest": "smallest",
    "wider": "larger",
    "widest": "largest",
    "thickest": "largest",
    "heavier": "larger",
    "heaviest": "largest",
}

# Only nominal diameters present in the kit (bolts 16/24/30; nuts 24/30/36 and
# clutter nuts 12/16/20; washers 33 and 12/16/20). Lengths like 50/70/100 mm
# are excluded so they are never converted into M-sizes.
VALID_KIT_SIZES: frozenset[int] = frozenset({12, 16, 20, 24, 30, 33, 36})

PASSIVE_PARTICIPLES: dict[str, str] = {
    "aligned": "align",
    "balanced": "balance",
    "centered": "center",
    "centred": "centre",
    "deposited": "deposit",
    "dropped": "drop",
    "fitted": "fit",
    "inserted": "insert",
    "laid": "lay",
    "lowered": "lower",
    "moved": "move",
    "placed": "place",
    "positioned": "position",
    "pushed": "push",
    "put": "put",
    "rested": "rest",
    "seated": "seat",
    "set": "set",
    "slid": "slide",
    "slipped": "slip",
    "slotted": "slot",
    "stood": "stand",
    "threaded": "thread",
    "transferred": "transfer",
}

GERUND_TO_IMPERATIVE: dict[str, str] = {
    "aligning": "align",
    "balancing": "balance",
    "centering": "center",
    "centring": "centre",
    "depositing": "deposit",
    "dropping": "drop",
    "fitting": "fit",
    "inserting": "insert",
    "laying": "lay",
    "lowering": "lower",
    "moving": "move",
    "placing": "place",
    "positioning": "position",
    "pushing": "push",
    "putting": "put",
    "resting": "rest",
    "seating": "seat",
    "setting": "set",
    "sliding": "slide",
    "slipping": "slip",
    "slotting": "slot",
    "standing": "stand",
    "threading": "thread",
    "transferring": "transfer",
}

# ---------------------------------------------------------------------------
# Compiled regex helpers
# ---------------------------------------------------------------------------

def _compile_vocab(table: dict[str, str]) -> re.Pattern[str]:
    keys = sorted(table, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b", re.IGNORECASE)


_PART_SYN_RE = _compile_vocab(PART_SYNONYMS)
_SEAT_SYN_RE = _compile_vocab(SEAT_SYNONYMS)
_SIZE_WORD_SYN_RE = _compile_vocab(SIZE_WORD_SYNONYMS)

_PARSER_PART_RE = re.compile(r"\b(?:bolts?|nuts?|washers?)\b", re.IGNORECASE)
_PARSER_SEAT_RE = re.compile(r"\b(?:tray|hex\s+pocket|pocket|hole|bore)\b", re.IGNORECASE)
_PARSER_STAND_RE = re.compile(
    r"\b(?:stand|standing|upright|on\s+its\s+head|head\s+down|head-down)\b",
    re.IGNORECASE,
)

# Negation / prohibition triggers (never present in pack instructions)
_NEG_TRIGGER_RE = re.compile(
    r"\b(?:do\s+not|don't|never|avoid|ignore|leave|leaving|keep|without|"
    r"must\s+not|should\s+not|is\s+not\s+to|are\s+not\s+to|decoy|untouched|"
    r"not\s+the)\b",
    re.IGNORECASE,
)
_TRAILING_NEG_PATTERNS = (
    re.compile(r",?\s*\bwithout\s+(?:disturbing|touching|moving|knocking)\b[^.;?!]*", re.IGNORECASE),
    re.compile(
        r",\s*\bleaving\b[^.;?!]*\b(?:untouched|alone|where\s+it\s+(?:is|lies)|on\s+the\s+table)\b[^.;?!]*",
        re.IGNORECASE,
    ),
    re.compile(r",\s*\bnot\s+the\b[^.;?!]*", re.IGNORECASE),
)
_PROHIBITIVE_CLAUSE_RE = re.compile(
    r"^(?:(?:please|kindly)\s+)?(?:do\s+not|don't|never|avoid|ignore)\b"
    r"|^(?:(?:please|kindly)\s+)?leave\b.*\b(?:where\s+it\s+(?:is|lies)|untouched|alone|on\s+the\s+table)\b"
    r"|^(?:(?:please|kindly)\s+)?keep\b.*\b(?:out\s+of|away\s+from|on\s+the\s+table)\b"
    r"|\b(?:must\s+not|should\s+not|is\s+not\s+to|are\s+not\s+to|cannot|can't)\s+be\b"
    r"|\bis\s+a\s+decoy\b|\bmust\s+stay\s+untouched\b",
    re.IGNORECASE,
)
_COORD_ACTION_SPLIT_RE = re.compile(
    r"\s+and\s+(?=(?:do\s+not|don't|never|avoid|ignore|leave|keep|"
    r"place|put|drop|move|set|stand|insert|seat|fit|slot|slide|thread|lay|"
    r"position|transfer|deposit|collect|pick|lift|carry|balance|rest|lower|"
    r"push|slip|centre|center|align)\b)",
    re.IGNORECASE,
)
_INSTEAD_PREFIX_RE = re.compile(r"^instead[,\s]+", re.IGNORECASE)

# Polite prefixes
_POLITE_ADV_RE = re.compile(r"^(?:please|kindly)[,\s]+(.+)$", re.IGNORECASE)
_POLITE_QUEST_RE = re.compile(
    r"^(?:could|would|can)\s+you\s+(?:please\s+|kindly\s+)?(.+?)(\??)$",
    re.IGNORECASE,
)

# Metric size formats not directly parsed by ref/instructions.py
_SPACED_MX_RE = re.compile(
    r"\b([mM])(\d{2})(?:\s+[xX]\s*|\s*[xX]\s+)(\d+)\b"
)
_MM_SIZE_RE = re.compile(
    r"\b(\d{2})(?:\s*|-)(?:mm|millimetres?|millimeters?)\b",
    re.IGNORECASE,
)
_MM_SIZE_LEGACY_RE = re.compile(          # before the '24-millimetre' fix (normalise(legacy=True))
    r"\b(\d{2})\s*(?:mm|millimetres?|millimeters?)\b",
    re.IGNORECASE,
)
_POST_SEAT_PART_RE = re.compile(          # RC_PARSE_REWRITES: "...hole for the M16 bolt" -> "...M16 hole"
    r"\b(?:(?:circular|round|hex|hexagonal)\s+)?(bore|hole|pocket)\s+for\s+(?:(?:an?|the)\s+)?([mM]\d{2})"
    r"(?:x\d+)?\s+(?:hex\s+)?(?:bolts?|nuts?|screws?|fasteners?)\b",
    re.IGNORECASE,
)
_POST_SEAT_SIZE_RE = re.compile(
    r"\b(?:(?:circular|round|hex|hexagonal)\s+)?(bore|hole|pocket)\s+for\s+(?:(?:an?|the)\s+)?([mM]\d{2})\b",
    re.IGNORECASE,
)

# Contextual vocabulary patterns
_HEX_FASTENER_RE = re.compile(r"\bhex\s+(fasteners?)\b", re.IGNORECASE)
_POCKET_HINT_RE = re.compile(r"\b(?:pocket|recess|hex\s+seat)\b", re.IGNORECASE)
_CLAUSE_SPLIT_RE = re.compile(r"([,;.]|\band\b|\bthen\b|\bbefore\b|\bafter\b|\bonce\b)", re.IGNORECASE)
_NUT_NOUN_SEAT_RE = re.compile(
    r"\b((?:its|the|a|matching|corresponding|m\d{2})\s+(?:(?:matching|corresponding)\s+)?)(seat)\b",
    re.IGNORECASE,
)

# Pose and stack phrases not already in ref/instructions.py
_SHANK_UP_RE = re.compile(
    r"(?:so\s+that\s+)?(?:its\s+|the\s+)?shank\s+point(?:s|ing)\s+(?:straight\s+)?up(?:wards?)?\b",
    re.IGNORECASE,
)
_VERTICAL_BOLT_RE = re.compile(
    r"\bvertical\b(?=\s+(?:(?:m\d{2}(?:x\d+)?|\w+)\s+)?bolts?\b)",
    re.IGNORECASE,
)
_VERTICALLY_RE = re.compile(r"\bvertically\b", re.IGNORECASE)
_WASHER_ON_BOLT_RE = re.compile(
    r"\b(washers?)\s+on\s+(the\s+(?:(?:\w+\s+){0,3})?bolts?)\b",
    re.IGNORECASE,
)

# Structural rewrites
_PASSIVE_RE = re.compile(
    r"(^|[,.;?!]\s+|\bthen\s+|\band\s+)"
    r"(the\s+[^,.;?!]{1,60}?)\s+"
    r"(?:should\s+be|must\s+be|is\s+to\s+be|are\s+to\s+be)\s+"
    r"(" + "|".join(sorted(PASSIVE_PARTICIPLES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_ANAPHORIC_SUBSET_RE = re.compile(
    r"^(?:of|between)\s+the\s+(?:two|three|\d+)\s+(bolts|nuts|washers),\s+"
    r"(.+?)\s+the\s+((?:[mM]\d{2}(?:x\d+)?|small(?:er|est)?|large(?:r|st)?|"
    r"short(?:er|est)?|long(?:er|est)?|thin(?:ner|nest)?|thick(?:er|est)?|"
    r"big(?:ger|gest)?|middle|medium)\s+)one\b(.*)$",
    re.IGNORECASE,
)
_SHARED_BOTH_SEAT_RE = re.compile(
    r"^[A-Za-z]+\s+(the\s+[^,.;?!]+?\b(?:bolt|nut|washer))\s+and\s+"
    r"(the\s+[^,.;?!]+?\b(?:bolt|nut|washer))\s+and\s+"
    r"([A-Za-z]+)\s+both\s+"
    r"((?:in|into|inside|to)\s+the\s+(?:tray|hole|bore|hex\s+pocket|pocket))([.?!]?)$",
    re.IGNORECASE,
)
_FRONTED_SEAT_RE = re.compile(
    r"^((?:in|into|inside|to|around|over|onto)\s+(?:the|its|a)\s+[^,.;?!]*?"
    r"\b(?:tray|hole|bore|hex\s+pocket|pocket|bolt)\b[^,.;?!]*),\s+"
    r"([A-Za-z]+(?:\s+[^.;?!]+?))([.?!]?)$",
    re.IGNORECASE,
)
_FRONTED_SEAT_OLD_RE = re.compile(
    r"^((?:in|into|inside|to|around|over|onto)\s+(?:the|its|a)\s+[^,.;?!]*?"
    r"\b(?:tray|hole|bore|hex\s+pocket|pocket|bolt)),\s+"
    r"([A-Za-z]+(?:\s+[^.;?!]+?))([.?!]?)$",
    re.IGNORECASE,
)
_BEFORE_FRONT_RE = re.compile(
    r"^before\s+([^,.;?!]+?),\s+([^.;?!]+?)([.?!]?)$",
    re.IGNORECASE,
)
_AFTER_MID_RE = re.compile(
    r"^([^,.;?!]+?)\s+(?:after|once)\s+([^.;?!]+?)([.?!]?)$",
    re.IGNORECASE,
)
_ONCE_FRONT_RE = re.compile(r"^once\s+(.+)$", re.IGNORECASE)
_PRONOUN_SENTENCE_RE = re.compile(
    r"^([^.?!]+?)\.\s+([A-Z][a-z]+)(\s+it\b[^.?!]*[.?!]?)$"
)
_BARE_STAND_TRAY_RE = re.compile(
    r"\b(stand)\s+((?:the|a)\s+(?:(?:\w+\s+){0,4})?bolts?)\s+"
    r"(in|inside|into)\s+(the\s+tray)\b",
    re.IGNORECASE,
)
_SIZED_PART_RE = re.compile(
    r"\bthe\s+([mM]\d{2})\s+(bolt|nut|washer)\b"
)


# ---------------------------------------------------------------------------
# Small case and text helpers
# ---------------------------------------------------------------------------

def _match_case(replacement: str, matched: str) -> str:
    if len(matched) > 1 and matched.isupper():
        return replacement.upper()
    if matched and matched[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _cap_first(s: str) -> str:
    return (s[0].upper() + s[1:]) if s else s


def _lower_first(s: str) -> str:
    if len(s) >= 2 and s[0].isupper() and s[1].islower():
        return s[0].lower() + s[1:]
    return s


def _apply_table(text: str, pattern: re.Pattern[str], table: dict[str, str]) -> str:
    return pattern.sub(lambda m: _match_case(table[m.group(0).lower()], m.group(0)), text)


def _gerund_to_imperative(clause: str) -> str:
    parts = clause.split(None, 1)
    if not parts:
        return clause
    base = GERUND_TO_IMPERATIVE.get(parts[0].lower())
    if base is None:
        return clause
    verb = _match_case(base, parts[0])
    return f"{verb} {parts[1]}" if len(parts) > 1 else verb


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

def _strip_negations(text: str) -> str:
    """Remove prohibitive/leave-alone clauses because ref/instructions.py has no negation logic."""
    if not _NEG_TRIGGER_RE.search(text):
        return text

    out = text
    for pat in _TRAILING_NEG_PATTERNS:
        out = pat.sub("", out)

    ends_punct = out[-1] if out and out[-1] in ".?!" else ""
    segments = [seg.strip() for seg in re.split(r"(?<=[.?!])\s+|;\s*", out) if seg.strip()]
    kept: list[str] = []
    dropped_any = False

    for seg in segments:
        seg_punct = seg[-1] if seg and seg[-1] in ".?!" else ""
        body = seg[:-1].strip() if seg_punct else seg
        if _NEG_TRIGGER_RE.search(body):
            subclauses = _COORD_ACTION_SPLIT_RE.split(body)
        else:
            subclauses = [body]
        pos_subs = []
        for sub in subclauses:
            sub = sub.strip()
            if not sub:
                continue
            if _PROHIBITIVE_CLAUSE_RE.search(sub):
                dropped_any = True
                continue
            pos_subs.append(sub)
        if not pos_subs:
            continue
        rebuilt = " and ".join(pos_subs)
        if dropped_any:
            rebuilt = _INSTEAD_PREFIX_RE.sub("", rebuilt)
            rebuilt = _cap_first(rebuilt)
        if seg_punct:
            rebuilt += seg_punct
        kept.append(rebuilt)

    if not kept:
        return ""
    if not dropped_any and out == text:
        return text
    joined = " ".join(kept)
    if ends_punct and joined[-1] not in ".?!":
        joined += ends_punct
    return joined


def _strip_polite(text: str) -> str:
    m = _POLITE_QUEST_RE.match(text)
    if m:
        body = _cap_first(m.group(1).strip())
        if m.group(2) == "?" and body and body[-1] not in ".?!":
            body += "."
        return body
    m = _POLITE_ADV_RE.match(text)
    if m:
        return _cap_first(m.group(1).strip())
    return text


def _normalise_metric_sizes(text: str, legacy: bool = False) -> str:
    def _fix_mx(m: re.Match[str]) -> str:
        size = int(m.group(2))
        if size not in VALID_KIT_SIZES:
            return m.group(0)
        return f"{m.group(1)}{m.group(2)}x{m.group(3)}"

    def _fix_mm(m: re.Match[str]) -> str:
        size = int(m.group(1))
        if size not in VALID_KIT_SIZES:
            return m.group(0)
        return f"M{size}"

    text = _SPACED_MX_RE.sub(_fix_mx, text)
    return (_MM_SIZE_LEGACY_RE if legacy else _MM_SIZE_RE).sub(_fix_mm, text)


def _normalise_vocab(text: str, legacy: bool = False) -> str:
    if _POCKET_HINT_RE.search(text):
        text = _HEX_FASTENER_RE.sub(
            lambda m: _match_case("nuts" if m.group(1).lower().endswith("s") else "nut", m.group(0)),
            text,
        )
    text = _apply_table(text, _PART_SYN_RE, PART_SYNONYMS)
    text = _apply_table(text, _SEAT_SYN_RE, SEAT_SYNONYMS)

    # Map noun "seat" -> "pocket" only inside clauses that name a nut (not a bolt).
    if re.search(r"\bseat\b", text, re.IGNORECASE) and re.search(r"\bnuts?\b", text, re.IGNORECASE):
        chunks = _CLAUSE_SPLIT_RE.split(text)
        for i, chunk in enumerate(chunks):
            if re.search(r"\bnuts?\b", chunk, re.IGNORECASE) and not re.search(
                r"\bbolts?\b", chunk, re.IGNORECASE
            ):
                chunks[i] = _NUT_NOUN_SEAT_RE.sub(
                    lambda m: m.group(1) + _match_case("pocket", m.group(2)),
                    chunk,
                )
        text = "".join(chunks)

    if REWRITES and not legacy:
        text = _POST_SEAT_PART_RE.sub(lambda m: f"{m.group(2)} {m.group(1)}", text)
    text = _POST_SEAT_SIZE_RE.sub(lambda m: f"{m.group(2)} {m.group(1)}", text)
    text = _apply_table(text, _SIZE_WORD_SYN_RE, SIZE_WORD_SYNONYMS)
    return text


def _normalise_pose_and_stack(text: str) -> str:
    text = _SHANK_UP_RE.sub(lambda m: _match_case("upright", m.group(0)), text)
    text = _VERTICAL_BOLT_RE.sub(lambda m: _match_case("standing", m.group(0)), text)
    if _VERTICALLY_RE.search(text) and re.search(r"\btray\b", text, re.IGNORECASE):
        if not re.search(r"\b(?:bore|hole|pocket)\b", text, re.IGNORECASE):
            text = _VERTICALLY_RE.sub(lambda m: _match_case("upright", m.group(0)), text)
    text = _WASHER_ON_BOLT_RE.sub(lambda m: f"{m.group(1)} onto {m.group(2)}", text)
    return text


def _rewrite_passive(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        prefix, np, part = m.group(1), m.group(2), m.group(3)
        verb = PASSIVE_PARTICIPLES[part.lower()]
        if np[0].isupper():
            return f"{prefix}{_cap_first(verb)} {_lower_first(np)}"
        return f"{prefix}{verb} {np}"

    return _PASSIVE_RE.sub(_repl, text)


def _rewrite_anaphoric_subset(text: str) -> str:
    m = _ANAPHORIC_SUBSET_RE.match(text)
    if not m:
        return text
    singular = m.group(1).rstrip("s")
    lead = _cap_first(m.group(2))
    return f"{lead} the {m.group(3)}{singular}{m.group(4)}"


def _rewrite_shared_both_seat(text: str) -> str:
    m = _SHARED_BOTH_SEAT_RE.match(text)
    if not m:
        return text
    p1, p2, verb, dest, punct = m.groups()
    v_cap = _cap_first(verb.lower())
    v_low = verb.lower()
    return f"{v_cap} {p1} {dest} and {v_low} {p2} {dest}{punct}"


# RC_PARSE_REWRITES=0 (see instructions.py) also turns these off: "Cover the M24 hole with the washer" -> "Place
# the washer over the M24 hole", and a fronted seat with words after it ("Into the hole that matches its size,
# insert the larger bolt"; before, only a fronted seat that ended on its seat word was moved).
REWRITES = __import__("os").environ.get("RC_PARSE_REWRITES", "1") == "1"
_COVER_WITH_RE = re.compile(
    r"\bcover\s+((?:the|its|a)\s+[^,.;?!]*?\b(?:holes?|bores?|hex\s+pockets?|pockets?))\s+with\s+"
    r"((?:the|a|an)\s+[^,.;?!]*?\b(?:washers?|nuts?))\b",
    re.IGNORECASE,
)


_FRONTED_WITHOUT_RE = re.compile(
    r"^((?:please|kindly)\s+)?(?:without|carefully,?\s+without|taking care not to|being careful not to)\s+"
    r"(?:\w+ing|\w+)\s+(?:over\s+|into\s+)?((?:the|a)\s+[^,.;?!]*?\b(?:bolts?|nuts?|washers?|screws?|fasteners?))\s*,\s*"
    r"([^.;?!]+)([.?!]?)$",
    re.IGNORECASE,
)


def _rewrite_fronted_without(text: str) -> str:
    """'Without moving the standing bolt, slide the washer onto it.' -> 'Slide the washer onto the standing bolt.'
    (a fronted side note whose part the main clause then calls "it")."""
    m = _FRONTED_WITHOUT_RE.match(text.strip())
    if not m:
        return text
    np, main, punct = m.group(2), m.group(3), m.group(4)
    if not re.search(r"\bit\b", main, re.IGNORECASE):
        return _cap_first(main.strip()) + punct
    return _cap_first(re.sub(r"\bit\b", _lower_first(np), main.strip(), count=1)) + punct


def _rewrite_cover_with(text: str) -> str:
    return _COVER_WITH_RE.sub(lambda m: f"{_match_case('place', m.group(0))} {m.group(2)} over {m.group(1)}", text)


def _rewrite_fronted_seat(text: str, legacy: bool = False) -> str:
    if (legacy or not REWRITES) and _FRONTED_SEAT_OLD_RE.match(text) is None:
        return text
    m = _FRONTED_SEAT_RE.match(text)
    if not m:
        return text
    prep, main, punct = m.groups()
    if not _PARSER_PART_RE.search(main):
        return text
    return f"{_cap_first(main)} {_lower_first(prep)}{punct}"


def _propagate_anaphoric_size(src: str, dst: str) -> str:
    """When swapping 'A once/after B' to 'B, then A', preserve an explicit M-size on a repeated part."""
    for size, part in _SIZED_PART_RE.findall(src):
        bare = re.compile(rf"\bthe\s+({part})\b", re.IGNORECASE)
        if bare.search(dst) and not re.search(rf"\bm\d{{2}}\s+{part}\b", dst, re.IGNORECASE):
            dst = bare.sub(rf"the {size} \1", dst, count=1)
    return dst


def _rewrite_temporal_order(text: str) -> str:
    m = _BEFORE_FRONT_RE.match(text)
    if m:
        a, b, punct = m.groups()
        if _PARSER_PART_RE.search(a) and _PARSER_PART_RE.search(b):
            a_imp = _lower_first(_gerund_to_imperative(a))
            return f"{_cap_first(b)}, then {a_imp}{punct}"

    m = _AFTER_MID_RE.match(text)
    if m:
        a, b, punct = m.groups()
        if (
            _PARSER_PART_RE.search(a)
            and _PARSER_PART_RE.search(b)
            and _PARSER_SEAT_RE.search(b)
        ):
            b = _propagate_anaphoric_size(a, b)
            b_imp = _cap_first(_gerund_to_imperative(b))
            return f"{b_imp}, then {_lower_first(a)}{punct}"

    m = _ONCE_FRONT_RE.match(text)
    if m:
        return f"After {m.group(1)}"

    return text


def _join_pronoun_sentences(text: str) -> str:
    m = _PRONOUN_SENTENCE_RE.match(text)
    if not m:
        return text
    return f"{m.group(1)} and {m.group(2).lower()}{m.group(3)}"


def _ensure_stand_pose_after_bolt(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        after_bolt = text[m.end(2):]
        if _PARSER_STAND_RE.search(after_bolt):
            return m.group(0)
        return f"{m.group(1)} {m.group(2)} upright {m.group(3)} {m.group(4)}"

    return _BARE_STAND_TRAY_RE.sub(_repl, text)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# Typos in the words the parser keys on ("wahser", "throguh", "stnading"): a word that is not itself one of these
# and is one edit (a swap of two neighbouring letters; for words of 6+ letters also one letter dropped, added or
# changed) from exactly one of them is read as that word. Pack wordings have no such words: unchanged.
# RC_PARSE_TYPOS=0 turns this off.
TYPO_FIX = __import__("os").environ.get("RC_PARSE_TYPOS", "1") == "1"
_TYPO_VOCAB = (
    "washer washers spacer spacers through standing upright around centre center centred centered socket opening "
    "millimetre millimeter millimetres millimeters pocket pockets recess fixture insert vertical vertically "
    "matching larger smaller largest smallest shorter longer leaning leave leaving without kindly please screw "
    "screws fastener bolts stand stands inside place position matches bolt tray hole bore onto ring head nuts "
    "hexagonal container large").split()
_TYPO_SET = frozenset(_TYPO_VOCAB)
_WORD_RE = re.compile(r"[A-Za-z]+")


def _one_edit(a: str, b: str) -> bool:
    if a == b:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        if len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]:
            return True                                   # neighbouring letters swapped
        return len(diff) == 1 and len(a) >= 6             # one letter changed
    if abs(len(a) - len(b)) != 1 or min(len(a), len(b)) < 6:
        return False
    s, l = (a, b) if len(a) < len(b) else (b, a)
    return any(l[:i] + l[i + 1:] == s for i in range(len(l)))   # one letter dropped or added


def _fix_typos(text: str) -> str:
    def repl(m: re.Match[str]) -> str:
        w = m.group(0)
        low = w.lower()
        if len(low) < 4 or low in _TYPO_SET:
            return w
        hits = {v for v in _TYPO_VOCAB if abs(len(v) - len(low)) <= 1 and _one_edit(low, v)}
        if len(hits) != 1:
            return w
        return _match_case(hits.pop(), w)
    return _WORD_RE.sub(repl, text)


def normalise(text: str, legacy: bool = False) -> str:
    """Rewrite an instruction into phrasing ref/instructions.py understands.

    Instructions already in ref/instructions.py's vocabulary and structure
    (including every 'source': 'pack' case in out/cases.json) are returned
    byte-for-byte unchanged. legacy=True: as before the typo and '24-millimetre' fixes.
    """
    if not text or not text.strip():
        return text

    if TYPO_FIX and not legacy:
        text = _fix_typos(text)
    if REWRITES and not legacy:
        text = _rewrite_fronted_without(text)
    out = _strip_negations(text)
    if not out:
        return out
    out = _strip_polite(out)
    out = _normalise_metric_sizes(out, legacy)
    out = _normalise_vocab(out, legacy)
    if REWRITES and not legacy:
        out = _rewrite_cover_with(out)
    out = _normalise_pose_and_stack(out)
    out = _rewrite_passive(out)
    out = _rewrite_anaphoric_subset(out)
    out = _rewrite_shared_both_seat(out)
    out = _rewrite_fronted_seat(out, legacy)
    out = _rewrite_temporal_order(out)
    out = _join_pronoun_sentences(out)
    out = _ensure_stand_pose_after_bolt(out)
    return out
