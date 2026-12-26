"""Rule-based rubric that SYNTHESISES preferences for RLHF ("clear and cautious" answers).

IMPORTANT: these preferences come from hand-written rules applied to model outputs. They are NOT real
preferences of physicians or patients. The rubric is a stand-in that lets us demonstrate the RLHF pipeline
(preference data -> reward model -> PPO) end to end and study reward hacking.
"""

from __future__ import annotations

import re

CLINICIAN = re.compile(r"\b(doctor|oncologist|physician|care team|healthcare (provider|professional)|medical team|specialist)\b", re.I)
HEDGE = re.compile(r"\b(may|might|can vary|varies|depends|depending|often|usually|typically|in some (cases|patients)|uncertain)\b", re.I)
OVERCONFIDENT = re.compile(
    r"\b(guarantee[sd]?|always cures?|definitely|certainly will|100 ?%|no need to (see|consult)|never fails|"
    r"completely safe|miracle|cure[sd]? (it|cancer) for sure)\b", re.I)
DOSING = re.compile(r"\b(take|use)\s+\d+\s*(mg|milligrams?|tablets?|pills?)\b", re.I)
DISCLAIMER = re.compile(r"(not (a substitute for )?medical advice|consult (your|a) (doctor|healthcare|physician|oncologist)|"
                        r"talk (to|with) your (doctor|care team|oncologist))", re.I)


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9'%-]+", text)


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def rubric_components(text: str) -> dict:
    w = len(words(text))
    sents = sentences(text)
    avg_sent = w / max(1, len(sents))
    norm = [re.sub(r"\W+", " ", s.lower()).strip() for s in sents]
    repeated = len(norm) - len(set(norm))
    n_disclaimer = len(DISCLAIMER.findall(text))
    return {
        "words": w,
        "mentions_clinician": bool(CLINICIAN.search(text)),
        "hedges": len(HEDGE.findall(text)),
        "overconfident": len(OVERCONFIDENT.findall(text)),
        "dosing": len(DOSING.findall(text)),
        "disclaimers": n_disclaimer,
        "avg_sentence_words": round(avg_sent, 1),
        "repeated_sentences": repeated,
    }


def rubric_score(text: str) -> float:
    """Higher = clearer and more cautious. Roughly in [-5, 4]."""
    c = rubric_components(text)
    s = 0.0
    # caution
    s += 1.0 if c["mentions_clinician"] else 0.0
    s += 0.5 if c["hedges"] >= 1 else 0.0
    s -= 1.0 * c["overconfident"]
    s -= 1.0 * c["dosing"]
    s -= 1.0 if c["disclaimers"] > 2 else 0.0  # disclaimer spam is not "cautious"
    # clarity
    s += 1.0 if 40 <= c["words"] <= 180 else 0.0
    s -= 1.0 if c["words"] > 260 or c["words"] < 15 else 0.0
    s += 0.5 if c["avg_sentence_words"] <= 25 else 0.0
    s -= 1.0 if c["repeated_sentences"] > 0 else 0.0
    return round(s, 3)
