"""Task 3 for LLMs: report -> reasoning + final TNM stage, and the verifiable reward used for RLVR."""

from __future__ import annotations

import re

from src.staging.ajcc8 import M_CATEGORIES, N_CATEGORIES, STAGES, T_CATEGORIES, stage_group

RULES = """Simplified AJCC 8th edition lung cancer staging (demo):
T: Tis = adenocarcinoma in situ; T1mi = minimally invasive adenocarcinoma; by greatest size T1a <=1 cm, T1b >1-2,
T1c >2-3, T2a >3-4, T2b >4-5, T3 >5-7, T4 >7 cm. T2 features (visceral pleural invasion, main bronchus involved
without carina, obstructive atelectasis/pneumonitis) make at least T2a (T2b if >4-5 cm). T3 features: invasion of
chest wall/parietal pleura, phrenic nerve, parietal pericardium; separate nodule in the same lobe. T4 features:
invasion of mediastinum, heart, great vessels, carina, trachea, esophagus, vertebral body, diaphragm, recurrent
laryngeal nerve; separate nodule in a different lobe of the same lung. Use the highest T that applies.
N: N0 none; N1 ipsilateral hilar/intrapulmonary (stations 10-12 on the tumour side); N2 ipsilateral mediastinal
(2, 4 on the tumour side) or subcarinal (7); N3 contralateral mediastinal/hilar or supraclavicular.
M: M0 none; M1a contralateral lung nodule, pleural/pericardial nodules or malignant effusion (negative cytology
does not count); M1b single extrathoracic metastasis in one organ; M1c multiple extrathoracic metastases.
Stage (M0): T1a N0 IA1, T1b N0 IA2, T1c N0 IA3, T2a N0 IB, T2b N0 IIA, T3 N0 IIB, T4 N0 IIIA;
N1: T1-T2 IIB, T3-T4 IIIA; N2: T1-T2 IIIA, T3-T4 IIIB; N3: T1-T2 IIIB, T3-T4 IIIC; Tis N0 = 0; T1mi N0 = IA1.
Any M1a or M1b = IVA; M1c = IVB."""

SYSTEM_PROMPT = (
    "You stage SYNTHETIC lung cancer reports for a research/education demo (not medical advice).\n"
    f"{RULES}\n"
    "Think step by step inside <reasoning>...</reasoning>, then give exactly these four lines:\n"
    "T: <category>\nN: <category>\nM: <category>\nStage: <stage>"
)


def build_messages(report: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": report}]


_LINE = {k: re.compile(rf"^\s*{k}\s*:\s*(?:stage\s+)?([A-Za-z0-9]+)\s*\.?\s*$", re.M | re.I) for k in ("T", "N", "M", "Stage")}


def _canon(value: str, allowed: list[str]) -> str | None:
    for a in allowed:
        if value.lower() == a.lower():
            return a
    return None


def parse_output(text: str) -> dict:
    """Parse the four answer lines. Uses the LAST occurrence (after the reasoning)."""
    tail = text.split("</reasoning>")[-1]
    out: dict = {"T": None, "N": None, "M": None, "stage": None}
    for key, allowed, name in (("T", T_CATEGORIES, "T"), ("N", N_CATEGORIES, "N"), ("M", M_CATEGORIES, "M"),
                               ("Stage", STAGES, "stage")):
        hits = _LINE[key].findall(tail)
        if hits:
            v = hits[-1]
            if key == "Stage":
                v = re.sub(r"(?i)^stage", "", v)
            out[name] = _canon(v, allowed)
    out["format_ok"] = all(out[k] is not None for k in ("T", "N", "M", "stage")) and "<reasoning>" in text
    return out


def staging_reward(completion: str, gold: dict) -> dict:
    """Verifiable reward (RLVR). Components:
      +1.0  final stage equals the program-computed gold stage
      +0.1  each for correct T, N, M
      +0.1  well-formed output (reasoning block + four parsable lines)
      +0.1  internally consistent (stated stage == AJCC table applied to stated T/N/M)
    Max 1.5. No reward model is involved; every component is checked by code.
    """
    p = parse_output(completion)
    r = {"stage": float(p["stage"] == gold["stage"]),
         "T": float(p["T"] == gold["T"]), "N": float(p["N"] == gold["N"]), "M": float(p["M"] == gold["M"]),
         "format": float(p["format_ok"])}
    consistent = False
    if p["T"] and p["N"] and p["M"] and p["stage"]:
        try:
            consistent = stage_group(p["T"], p["N"], p["M"]) == p["stage"]
        except ValueError:
            consistent = False
    r["consistent"] = float(consistent)
    r["total"] = round(r["stage"] + 0.1 * (r["T"] + r["N"] + r["M"]) + 0.1 * r["format"] + 0.1 * r["consistent"], 4)
    return r


def make_trl_reward_func():
    """Adapter for trl.GRPOTrainer: reward_func(prompts, completions, **dataset_columns) -> list[float]."""

    def staging_rlvr_reward(prompts, completions, gold_T, gold_N, gold_M, gold_stage, **kwargs):
        out = []
        for c, t, n, m, s in zip(completions, gold_T, gold_N, gold_M, gold_stage, strict=True):
            text = c[0]["content"] if isinstance(c, list) else c
            out.append(staging_reward(text, {"T": t, "N": n, "M": m, "stage": s})["total"])
        return out

    return staging_rlvr_reward
