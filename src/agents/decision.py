"""Rule-based decision layer. No LLM here: same input, same decision, always.

The rules are design choices, not a trained model. No dataset links claim
text, photo and policy data, so the combined decision has no measured accuracy.
"""
from __future__ import annotations

from src.agents.base import Blackboard

EXPECTED = ("image", "text", "tabular")
# None = use the threshold saved with the Random Forest.
TABULAR_THRESHOLD_OVERRIDE: float | None = None
# Photo vs report severity must differ by this many levels to be flagged.
# 1 level is not flagged: the CNN confuses neighbouring levels about 30% of the time.
SEVERITY_GAP_FLAG = 2


def _evidence(msg) -> dict:
    if msg is None:
        return {"status": "not_run"}
    return {"status": msg.status, "score": msg.score,
            "payload": dict(msg.payload), "explanation": list(msg.explanation)}


def decide(board: Blackboard, claim_id: str | None = None) -> dict:
    image, text, tabular = (board.get(n) for n in EXPECTED)
    ok = lambda m: m is not None and m.status == "ok"  # noqa: E731
    flags: list[str] = []
    notes: list[str] = []

    # Rule 1: the Random Forest is the only model trained on real fraud labels.
    if ok(tabular):
        threshold = TABULAR_THRESHOLD_OVERRIDE or tabular.payload["threshold"]
        if tabular.score >= threshold:
            flags.append(f"tabular fraud probability {tabular.score:.1%} reaches the threshold {threshold:.0%}")
    else:
        notes.append("tabular model unavailable: " + (tabular.explanation[0] if tabular else "not run"))

    # Rule 2: photo and report must roughly agree on how severe the damage is.
    if ok(image) and ok(text):
        photo, claimed = image.payload["severity_level"], text.payload["claimed_level"]
        if photo is not None and claimed is not None:
            gap = abs(photo - claimed)
            if gap >= SEVERITY_GAP_FLAG:
                flags.append(f"report claims {text.payload['claimed_severity']} damage but the photo shows "
                             f"{image.payload['severity']}")
            elif gap == 1:
                notes.append("photo and report differ by one severity level (within the CNN's usual error)")
    for agent, msg in (("image", image), ("text", text)):
        if not ok(msg):
            notes.append(f"{agent} not checked: " + (msg.explanation[0] if msg else "not run"))

    # Rule 3: red flags written by the LLM are shown to the reviewer, never used
    # to decide (small local models can invent them).
    if ok(text) and text.payload["red_flags"]:
        notes.append("text red flags (for the reviewer): " + "; ".join(text.payload["red_flags"]))

    if flags:
        decision = "REVIEW"
    elif ok(tabular):
        decision = "NORMAL"
    else:
        decision = "INSUFFICIENT_EVIDENCE"

    return {
        "claim_id": claim_id,
        "decision": decision,
        "flags": flags,
        "notes": notes,
        "missing": board.missing(EXPECTED),
        "evidence": {"image": _evidence(image), "text": _evidence(text), "tabular": _evidence(tabular)},
        "policy": "rule-based decision; combined performance not measured",
    }
