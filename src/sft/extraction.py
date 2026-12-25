"""Task 2: report -> JSON extraction. Prompt, parsing, normalisation and per-field metrics."""

from __future__ import annotations

import json
import re

from src.data.synth import EGFR_VALUES, EXTRACTION_FIELDS, HISTOLOGIES, KRAS_VALUES

SYSTEM_PROMPT = (
    "You extract structured fields from a SYNTHETIC lung cancer pathology/CT report (research/education only).\n"
    "Return ONLY a JSON object with exactly these keys: " + ", ".join(EXTRACTION_FIELDS) + ".\n"
    "Rules:\n"
    "- Use null when a field is not stated, or the test is pending.\n"
    f"- histology: one of {json.dumps(HISTOLOGIES)}.\n"
    "- tumor_size_cm: number in centimetres for the CURRENT greatest dimension of the primary tumour (convert mm).\n"
    "- T, N, M: copy only if an explicit TNM classification is printed (e.g. \"T2a\", \"N1\", \"M0\", without p/c prefix); otherwise null.\n"
    f"- EGFR: one of {json.dumps(EGFR_VALUES)}.\n"
    "- ALK: \"positive\" or \"negative\".\n"
    f"- KRAS: one of {json.dumps(KRAS_VALUES)}.\n"
    "- PD_L1: integer tumour proportion score in percent (use 0 for <1%)."
)


def build_messages(report: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": report}]


def target_json(gold: dict) -> str:
    return json.dumps({k: gold[k] for k in EXTRACTION_FIELDS}, ensure_ascii=False)


def to_sft_example(rec: dict) -> dict:
    """Conversational prompt-completion format (TRL computes loss on the completion only)."""
    return {"prompt": build_messages(rec["report_extraction"]),
            "completion": [{"role": "assistant", "content": target_json(rec["extraction"])}]}


_JSON_RE = re.compile(r"\{.*\}", re.S)


def parse_json(text: str) -> dict | None:
    """Return the first JSON object in `text` if it parses and is a dict, else None."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    m = _JSON_RE.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def normalize(field: str, v):
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip()
        if s.lower() in ("", "null", "none", "n/a", "not stated", "unknown", "pending"):
            return None
    if field == "tumor_size_cm":
        try:
            return round(float(str(v).lower().replace("cm", "").strip()), 1)
        except ValueError:
            return str(v)
    if field == "PD_L1":
        s = str(v).strip().replace("%", "")
        if s.startswith("<1") or s.lower().startswith("less than 1"):
            return 0
        try:
            return int(round(float(s)))
        except ValueError:
            return s
    if field in ("T", "N", "M"):
        s = str(v).strip()
        s = re.sub(r"^[pcy]+(?=[TNM])", "", s)  # drop p/c/y prefixes
        return s[0].upper() + s[1:] if s else None
    s = str(v).strip().lower().replace("wild type", "wild-type").replace("wt", "wild-type") if field in ("EGFR", "KRAS") else str(v).strip().lower()
    if field == "KRAS":
        s = s.replace("p.", "").upper() if s != "wild-type" else s
    if field == "EGFR" and s == "l858r":
        s = "L858R"
    return s


def field_scores(preds: list[dict | None], golds: list[dict]) -> dict:
    """Per-field slot F1. A wrong non-null prediction counts as both FP and FN. Invalid JSON = all null."""
    out = {}
    for f in EXTRACTION_FIELDS:
        tp = fp = fn = correct = 0
        for p, g in zip(preds, golds, strict=True):
            pv = normalize(f, (p or {}).get(f))
            gv = normalize(f, g[f])
            if pv is not None and gv is not None and pv == gv:
                tp += 1
            else:
                if pv is not None:
                    fp += 1
                if gv is not None:
                    fn += 1
            correct += pv == gv
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[f] = {"f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
                  "precision": round(prec, 4), "recall": round(rec, 4), "accuracy_incl_null": round(correct / len(golds), 4),
                  "support": tp + fn}
    out["macro_f1"] = round(sum(out[f]["f1"] for f in EXTRACTION_FIELDS) / len(EXTRACTION_FIELDS), 4)
    out["valid_json_rate"] = round(sum(p is not None for p in preds) / len(preds), 4)
    out["all_fields_exact"] = round(sum(
        p is not None and all(normalize(f, p.get(f)) == normalize(f, g[f]) for f in EXTRACTION_FIELDS)
        for p, g in zip(preds, golds, strict=True)) / len(golds), 4)
    return out
