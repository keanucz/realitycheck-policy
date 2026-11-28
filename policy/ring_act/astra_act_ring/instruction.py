# Vendored from jooncodex's ring ACT candidate (team release jooncodex-ring-act-c3d42e5, source commit
# c3d42e5 on jooncodex/astra-act-ring), code/experiments/astra_act_ring/instruction.py. Code unchanged except import paths:
# experiments.astra_act.* -> relative (policy.ring_act.astra_act.*).
"""Read the washer-on-bolt relation and the target bolt size from the instruction."""

import re

WASHER = r"\b(?:washer|ring|spacer)\b"
BOLT = r"\b(?:bolt|screw|fastener|shank|shaft)\b"
RELATION = r"\b(?:around|over|onto|on)\b"


def placement_text(instruction):
    text = instruction.lower()
    # Ignore trailing instructions about keeping a decoy undisturbed.
    return re.split(r"\b(?:without|leaving)\b", text, maxsplit=1)[0]


def is_ring(instruction):
    text = placement_text(instruction)
    if re.search(r"\b(?:not|never|avoid|don't)\b", text):
        return False
    # A fixture assembly needs a second action, even if it also names a washer.
    if re.search(
        r"\b(?:bore|hole|pocket|socket|lying)\b|\b(?:in|into|to)\s+(?:the\s+)?(?:tray|bin)\b", text
    ):
        return False
    forward = rf"{WASHER}.*?{RELATION}\s+(?:the\s+)?[^,.]*?{BOLT}"
    reversed_order = rf"{RELATION}\s+(?:the\s+)?[^,.]*?{BOLT},\s*(?:place|drop|put|fit|slide)\b.*?{WASHER}"
    return bool(re.search(forward, text) or re.search(reversed_order, text))


def bolt_size(instruction):
    text = placement_text(instruction)
    match = re.search(
        r"\bm\s*(24|30)(?:\s*[x×]\s*\d+)?\b|\b(24|30)\s*(?:mm|millimet(?:er|re)s?)\b",
        text,
    )
    return int(match.group(1) or match.group(2)) if match else None
