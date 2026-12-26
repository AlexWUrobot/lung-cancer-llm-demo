"""Rule-based baseline for task 3: regex feature extraction + src.staging.ajcc8 tables.

Two variants are evaluated:
  * extended=False: written against the phrasing of the TRAINING templates only (variants 0-2), the way an
    engineer would write rules from the data they can see.
  * extended=True: the same rules plus patterns added after inspecting VALIDATION errors (never test). This is
    the realistic protocol for a rule system developed on train+val. Val/test templates use some wording the rules never saw, so the
test score measures how brittle hand-written rules are under distribution shift. Note that the same
author wrote the templates and these rules, which makes this baseline optimistic on training phrasing.
"""

from __future__ import annotations

import re

from src.staging.ajcc8 import MetastasisFeatures, TumorFeatures, assign_m, assign_n, assign_t, stage_group

LOBE_PAT = r"(right upper lobe|right middle lobe|right lower lobe|left upper lobe|left lower lobe|RUL|RML|RLL|LUL|LLL)"
_LOBE_NORM = {"rul": "RUL", "rml": "RML", "rll": "RLL", "lul": "LUL", "lll": "LLL", "right upper lobe": "RUL",
              "right middle lobe": "RML", "right lower lobe": "RLL", "left upper lobe": "LUL", "left lower lobe": "LLL"}

T3_WORDS = {"chest wall": "chest wall", "parietal pleura": "chest wall", "phrenic nerve": "phrenic nerve",
            "parietal pericardium": "parietal pericardium"}
T4_WORDS = {"mediastin": "mediastinum", "superior vena cava": "great vessels", "pulmonary artery": "great vessels",
            "aort": "great vessels", "carina": "carina", "trachea": "trachea", "esophagus": "esophagus",
            "vertebral body": "vertebral body", "diaphragm": "diaphragm", "left atrium": "heart",
            "recurrent laryngeal nerve": "recurrent laryngeal nerve"}
ORGANS = {"brain": "brain", "liver": "liver", "adrenal": "adrenal", "bone": "bone"}


def _lobe(s: str) -> str:
    return _LOBE_NORM[s.lower()]


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.;])\s+|\n", text) if s.strip()]


def primary_lobe(text: str) -> str | None:
    for pat in (rf"Site:\s*{LOBE_PAT}", rf"of the {LOBE_PAT}", rf"{LOBE_PAT} mass"):
        m = re.search(pat, text, re.I)
        if m:
            return _lobe(m.group(1))
    m = re.search(LOBE_PAT, text, re.I)
    return _lobe(m.group(1)) if m else None


def tumor_size(text: str, extended: bool = False) -> float | None:
    m = re.search(r"Tumor size:\s*(\d+(?:\.\d+)?)\s*x", text, re.I)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+)\s*mm spiculated mass", text, re.I)
    if m:
        return int(m.group(1)) / 10
    m = re.search(r"measuring\s*(\d+(?:\.\d+)?)\s*cm in greatest dimension", text, re.I)
    if m:
        return float(m.group(1))
    if extended:  # added from val errors
        m = re.search(r"greatest diameter approx\.?\s*(\d+(?:\.\d+)?)\s*cm", text, re.I)
        if m:
            return float(m.group(1))
    return None


def _negated(sent: str) -> bool:
    return bool(re.search(r"\bno\b|negative|not identified|no evidence", sent, re.I))


def parse_features(text: str, extended: bool = False) -> tuple[TumorFeatures, list[str], MetastasisFeatures, dict]:
    plobe = primary_lobe(text)
    side = None if plobe is None else ("right" if plobe.startswith("R") else "left")
    tf = TumorFeatures(size_cm=tumor_size(text, extended))
    info = {"primary_lobe": plobe, "side": side}

    if re.search(r"adenocarcinoma in situ|\bAIS\b", text, re.I):
        tf.in_situ = True
    if re.search(r"minimally invasive adenocarcinoma|\bMIA\b", text, re.I) or (
            extended and re.search(r"adenocarcinoma, minimally invasive", text, re.I)):
        tf.minimally_invasive_adenocarcinoma = True

    mets = MetastasisFeatures()
    for sent in _sentences(text):
        low = sent.lower()
        # Visceral pleura
        if re.search(r"visceral pleural invasion:\s*present|VPI\+|beyond the elastic layer of the visceral pleura", sent, re.I):
            tf.visceral_pleura = True
        # Main bronchus / atelectasis
        if re.search(r"main(stem)? bronchus", sent, re.I) and not _negated(sent):
            tf.main_bronchus = True
        if re.search(r"obstructive atelectasis|post-obstructive (pneumonitis|collapse)", sent, re.I):
            tf.atelectasis_or_pneumonitis = True
        # Direct invasion of structures (train phrasings)
        if re.search(r"direct invasion of the|invasion \+|infiltrates the", sent, re.I) and not _negated(sent):
            for w, s in {**T3_WORDS, **T4_WORDS}.items():
                if w in low:
                    tf.invaded_structures.append(s)
                    break
        if extended:  # added from val errors
            if re.search(r"visceral pleura breached", sent, re.I):
                tf.visceral_pleura = True
            if re.search(r":\s*involved by tumor", sent, re.I):
                for w, s_ in {**T3_WORDS, **T4_WORDS}.items():
                    if w in low:
                        tf.invaded_structures.append(s_)
                        break
            if re.search(r"same-lobe tumor deposit", sent, re.I):
                tf.same_lobe_nodule = True
            if re.search(r"ipsilateral, separate lobe", sent, re.I):
                tf.ipsilateral_other_lobe_nodule = True
            if re.search(r"opposite-lung nodule.*metastatic", sent, re.I):
                mets.contralateral_lung_nodule = True
            if re.search(r"pleural fluid cytology:\s*malignant|pleural nodularity c/w metastatic|pericardial fluid:\s*malignant",
                         sent, re.I):
                mets.pleural_or_pericardial_disease = True
            m = re.search(r":\s*(one|\d+) metastatic deposits?", sent, re.I)
            if m:
                n = 1 if m.group(1).lower() == "one" else int(m.group(1))
                for w, o in ORGANS.items():
                    if w in low:
                        mets.extrathoracic[o] = mets.extrathoracic.get(o, 0) + n
        # Separate tumour nodules
        if re.search(r"same lobe", sent, re.I) and re.search(r"nodule", sent, re.I):
            tf.same_lobe_nodule = True
        elif re.search(r"different ipsilateral lobe", sent, re.I):
            tf.ipsilateral_other_lobe_nodule = True
        elif re.search(r"(add'l nodule|second tumor nodule|separate tumor nodule)", sent, re.I):
            m = re.search(LOBE_PAT, sent, re.I)
            if m and plobe:
                nl = _lobe(m.group(1))
                if nl == plobe:
                    tf.same_lobe_nodule = True
                elif nl[0] == plobe[0]:
                    tf.ipsilateral_other_lobe_nodule = True
                else:
                    mets.contralateral_lung_nodule = True
        # M1a
        if re.search(r"contralateral lung, consistent with metastasis|contralat lung met|metastatic nodule is present in the opposite lung", sent, re.I):
            mets.contralateral_lung_nodule = True
        if re.search(r"cytology positive for malignan|malignant pleural effusion|pleural fluid contains malignant|"
                     r"pleural metastases|pleural mets|pleural-based metastatic|malignant pericardial|"
                     r"pericardial fluid is positive", sent, re.I):
            mets.pleural_or_pericardial_disease = True
        # M1b / M1c (train phrasings)
        m = re.search(r"solitary metastasis in the|single (\w+) met\b|single metastatic lesion in the", sent, re.I)
        if m:
            for w, o in ORGANS.items():
                if w in low:
                    mets.extrathoracic[o] = mets.extrathoracic.get(o, 0) + 1
        m = re.search(r"(\d+) metastases in the|multiple \((\d+)\) (\w+) mets|there are (\d+) metastatic lesions in the", sent, re.I)
        if m:
            n = int(next(g for g in m.groups() if g and g.isdigit()))
            for w, o in ORGANS.items():
                if w in low:
                    mets.extrathoracic[o] = mets.extrathoracic.get(o, 0) + n

    nodes = parse_nodes(text, side, extended)
    info["positive_stations"] = nodes[1]
    return tf, nodes[0], mets, info


def _station_group(label: str, side: str | None) -> str | None:
    label = label.strip()
    if "supraclavicular" in label.lower():
        return "supraclavicular"
    m = re.fullmatch(r"(\d+)([RL])?", label)
    if not m:
        return None
    num, lat = int(m.group(1)), m.group(2)
    if num == 7:
        return "subcarinal"
    ipsi = side is None or lat is None or (lat == "R") == (side == "right")
    if num in (10,):
        return "ipsilateral hilar" if ipsi else "contralateral hilar"
    if num in (11, 12, 13, 14):
        return "ipsilateral intrapulmonary" if ipsi else "contralateral hilar"
    if num in (2, 4):
        return "ipsilateral mediastinal" if ipsi else "contralateral mediastinal"
    return None


def parse_nodes(text: str, side: str | None, extended: bool = False) -> tuple[list[str], list[str]]:
    pos: list[str] = []
    # Variant 0: "station 10R 1/2"
    for lab, k in re.findall(r"(?:station\s+)?((?:\d+[RL]?)|(?:(?:right|left) supraclavicular))\s+(\d+)/\d+", text, re.I):
        if int(k) > 0:
            pos.append(lab)
    # Variant 1: "EBUS-TBNA: positive for malignancy at 4R, 7; negative at ..."
    m = re.search(r"positive for malignancy at ([^;.]+)", text, re.I)
    if m:
        pos += [x.strip() for x in m.group(1).split(",")]
    # Variant 2: "Metastatic carcinoma is present in lymph node(s) station 10R, right supraclavicular; nodes ..."
    m = re.search(r"present in lymph node\(s\) ([^;]+);", text, re.I)
    if m:
        pos += [x.replace("station", "").strip() for x in m.group(1).split(",")]
    if extended:  # added from val errors: "LN 2R: + (metastatic)"
        pos += re.findall(r"LN\s+(\d+[RL]?|(?:right|left) supraclavicular):\s*\+", text, re.I)
    groups = [g for g in (_station_group(p, side) for p in pos) if g]
    return groups, pos


def predict_stage(text: str, extended: bool = False) -> dict:
    tf, nodes, mets, info = parse_features(text, extended)
    try:
        t = assign_t(tf)
    except ValueError:
        t = "TX"
    n, m = assign_n(nodes), assign_m(mets)
    return {"T": t, "N": n, "M": m, "stage": stage_group(t, n, m), "debug": info}
