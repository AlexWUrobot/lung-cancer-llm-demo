"""Synthetic lung-cancer pathology/CT report generator.

ALL REPORTS ARE SYNTHETIC. No real patient data is used or imitated.
Research/education only, not medical advice.

Each case is sampled as latent structured facts (tumour, nodes, metastases, biomarkers), then
rendered to free text by one of 12 "report templates". A template fixes the layout and the phrasing
variant used for every element. Variant 3 of each element and layout 3 are used ONLY by val/test
templates, so the test set contains wording the training set never shows (no template leakage).

Gold labels:
  * extraction: fields as *stated* in the text (T/N/M are null unless an explicit TNM line is
    printed; biomarkers that are pending or not mentioned are null).
  * staging: T/N/M/stage derived from the latent facts with src.staging.ajcc8.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.staging.ajcc8 import MetastasisFeatures, TumorFeatures, stage_from_features

SYNTHETIC_BANNER = "[SYNTHETIC REPORT - NOT REAL PATIENT DATA]"
EXTRACTION_FIELDS = ["histology", "tumor_size_cm", "T", "N", "M", "EGFR", "ALK", "KRAS", "PD_L1"]

HISTOLOGIES = [
    "adenocarcinoma",
    "squamous cell carcinoma",
    "large cell carcinoma",
    "adenosquamous carcinoma",
    "small cell carcinoma",
]
EGFR_VALUES = ["exon 19 deletion", "L858R", "exon 20 insertion", "wild-type"]
KRAS_VALUES = ["G12C", "G12D", "G12V", "wild-type"]
ALK_VALUES = ["positive", "negative"]

LOBES = {"right": ["right upper lobe", "right middle lobe", "right lower lobe"],
         "left": ["left upper lobe", "left lower lobe"]}
LOBE_ABBR = {"right upper lobe": "RUL", "right middle lobe": "RML", "right lower lobe": "RLL",
             "left upper lobe": "LUL", "left lower lobe": "LLL"}

# Template id -> (layout, variant per element, split).
# Elements: hist, size, loc, pleura, struct, nodes, mets, egfr, alk, kras, pdl1, neg
TEMPLATES: dict[int, dict] = {
    0: dict(layout=0, v=dict(hist=0, size=0, loc=0, pleura=0, struct=0, nodes=0, mets=0, bio=0, neg=0), split="train"),
    1: dict(layout=1, v=dict(hist=1, size=1, loc=1, pleura=1, struct=1, nodes=1, mets=1, bio=1, neg=1), split="train"),
    2: dict(layout=2, v=dict(hist=2, size=2, loc=0, pleura=2, struct=2, nodes=2, mets=2, bio=2, neg=2), split="train"),
    3: dict(layout=0, v=dict(hist=1, size=2, loc=1, pleura=0, struct=1, nodes=2, mets=0, bio=1, neg=0), split="train"),
    4: dict(layout=1, v=dict(hist=2, size=0, loc=0, pleura=1, struct=2, nodes=0, mets=1, bio=2, neg=1), split="train"),
    5: dict(layout=2, v=dict(hist=0, size=1, loc=1, pleura=2, struct=0, nodes=1, mets=2, bio=0, neg=2), split="train"),
    6: dict(layout=0, v=dict(hist=2, size=1, loc=0, pleura=1, struct=0, nodes=2, mets=1, bio=0, neg=2), split="train"),
    7: dict(layout=2, v=dict(hist=1, size=0, loc=1, pleura=0, struct=2, nodes=1, mets=0, bio=2, neg=1), split="train"),
    8: dict(layout=3, v=dict(hist=3, size=3, loc=0, pleura=3, struct=1, nodes=3, mets=0, bio=3, neg=3), split="val"),
    9: dict(layout=1, v=dict(hist=0, size=3, loc=1, pleura=2, struct=3, nodes=0, mets=3, bio=1, neg=3), split="val"),
    10: dict(layout=3, v=dict(hist=3, size=2, loc=1, pleura=3, struct=3, nodes=3, mets=3, bio=3, neg=0), split="test"),
    11: dict(layout=0, v=dict(hist=1, size=3, loc=0, pleura=0, struct=3, nodes=3, mets=2, bio=3, neg=3), split="test"),
}
SPLIT_TEMPLATES = {s: [k for k, t in TEMPLATES.items() if t["split"] == s] for s in ("train", "val", "test")}


@dataclass
class Case:
    case_id: str
    template_id: int
    side: str
    lobe: str
    histology: str
    tumor: TumorFeatures
    dims: list[float]
    prior_size_cm: float | None
    nodes_pos: list[tuple[str, str]]  # (group, station label)
    nodes_neg: list[tuple[str, str]]
    mets: MetastasisFeatures
    met_sites: list[str]  # display strings for positive M findings
    egfr: str | None
    alk: str | None
    kras: str | None
    pdl1: int | None
    pending: list[str]
    show_tnm_line: bool
    distractors: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------------
# Sampling latent facts
# --------------------------------------------------------------------------------------------
BOUNDARY_SIZES = [1.0, 2.0, 3.0, 4.0, 5.0, 7.0]
T3_DISPLAY = {"chest wall": ["chest wall", "parietal pleura and chest wall"], "phrenic nerve": ["phrenic nerve"],
              "parietal pericardium": ["parietal pericardium"]}
T4_DISPLAY = {"mediastinum": ["mediastinal fat", "mediastinum"], "great vessels": ["superior vena cava", "main pulmonary artery", "aortic wall"],
              "carina": ["carina"], "trachea": ["distal trachea"], "esophagus": ["esophagus"],
              "vertebral body": ["T4 vertebral body", "T6 vertebral body"], "diaphragm": ["diaphragm"],
              "heart": ["left atrium"], "recurrent laryngeal nerve": ["recurrent laryngeal nerve"]}


def _stations(side: str) -> dict[str, list[str]]:
    s, o = ("R", "L") if side == "right" else ("L", "R")
    return {
        "ipsilateral hilar": [f"10{s}"],
        "ipsilateral intrapulmonary": [f"11{s}", f"12{s}"],
        "ipsilateral mediastinal": [f"2{s}", f"4{s}"],
        "subcarinal": ["7"],
        "contralateral mediastinal": [f"2{o}", f"4{o}"],
        "contralateral hilar": [f"10{o}"],
        "supraclavicular": [f"{'right' if s == 'R' else 'left'} supraclavicular", f"{'left' if s == 'R' else 'right'} supraclavicular"],
    }


def sample_case(rng: random.Random, case_id: str, template_id: int) -> Case:
    side = rng.choice(["right", "right", "left"])
    lobe = rng.choice(LOBES[side])
    histology = rng.choices(HISTOLOGIES, weights=[50, 25, 7, 6, 12])[0]

    tumor = TumorFeatures()
    r = rng.random()
    if r < 0.03:
        tumor.in_situ = True
        histology = "adenocarcinoma"
        size = round(rng.uniform(0.4, 2.8), 1)
    elif r < 0.06:
        tumor.minimally_invasive_adenocarcinoma = True
        histology = "adenocarcinoma"
        size = round(rng.uniform(0.6, 2.9), 1)
    else:
        size = rng.choice(BOUNDARY_SIZES) if rng.random() < 0.15 else round(rng.choice(
            [rng.uniform(0.5, 3.0), rng.uniform(0.5, 3.0), rng.uniform(3.0, 5.0), rng.uniform(5.0, 9.5)]), 1)
        tumor.visceral_pleura = rng.random() < 0.15
        tumor.main_bronchus = rng.random() < 0.08
        tumor.atelectasis_or_pneumonitis = rng.random() < 0.1
        if rng.random() < 0.08:
            tumor.invaded_structures.append(rng.choice(list(T3_DISPLAY)))
        if rng.random() < 0.05:
            tumor.invaded_structures.append(rng.choice(list(T4_DISPLAY)))
        tumor.same_lobe_nodule = rng.random() < 0.07
        tumor.ipsilateral_other_lobe_nodule = rng.random() < 0.05 and len(LOBES[side]) > 1
    size = max(size, 0.4)
    tumor.size_cm = size
    dims = sorted([size] + [round(size * rng.uniform(0.5, 0.95), 1) for _ in range(2)], reverse=True)
    prior = round(size * rng.uniform(0.5, 0.9), 1) if rng.random() < 0.3 else None

    st = _stations(side)
    nodes_pos: list[tuple[str, str]] = []
    if not tumor.in_situ:
        level = rng.choices(["N0", "N1", "N2", "N3"], weights=[60, 16, 15, 9])[0]
        if level in ("N1", "N2", "N3") and rng.random() < 0.7:
            g = rng.choice(["ipsilateral hilar", "ipsilateral intrapulmonary"])
            nodes_pos.append((g, rng.choice(st[g])))
        if level in ("N2", "N3"):
            g = rng.choice(["ipsilateral mediastinal", "subcarinal"])
            nodes_pos.append((g, rng.choice(st[g])))
        if level == "N3":
            g = rng.choice(["contralateral mediastinal", "contralateral hilar", "supraclavicular"])
            nodes_pos.append((g, rng.choice(st[g])))
        if level == "N1" and not nodes_pos:
            nodes_pos.append(("ipsilateral hilar", st["ipsilateral hilar"][0]))
    pos_labels = {lab for _, lab in nodes_pos}
    neg_candidates = [(g, lab) for g in ("ipsilateral hilar", "ipsilateral intrapulmonary", "ipsilateral mediastinal", "subcarinal")
                      for lab in st[g] if lab not in pos_labels]
    nodes_neg = rng.sample(neg_candidates, k=min(len(neg_candidates), rng.randint(1, 4)))

    mets = MetastasisFeatures()
    met_sites: list[str] = []
    if not tumor.in_situ and rng.random() < 0.18:
        kind = rng.choice(["M1a", "M1b", "M1c"])
        if kind == "M1a":
            if rng.random() < 0.5:
                mets.pleural_or_pericardial_disease = True
                met_sites.append(rng.choice(["malignant pleural effusion", "pleural nodules", "malignant pericardial effusion"]))
            else:
                mets.contralateral_lung_nodule = True
                met_sites.append("contralateral nodule")
        else:
            organs = ["brain", "liver", "adrenal", "bone"]
            if kind == "M1b":
                o = rng.choice(organs)
                mets.extrathoracic = {o: 1}
            else:
                if rng.random() < 0.5:
                    mets.extrathoracic = {rng.choice(organs): rng.randint(2, 5)}
                else:
                    mets.extrathoracic = {o: 1 for o in rng.sample(organs, 2)}
            met_sites.extend(mets.extrathoracic)

    egfr = alk = kras = None
    pdl1 = None
    pending: list[str] = []
    if histology in ("adenocarcinoma", "adenosquamous carcinoma", "large cell carcinoma") or rng.random() < 0.3:
        driver = rng.choices(["EGFR", "ALK", "KRAS", "none"], weights=[25, 7, 25, 43])[0]
        if rng.random() < 0.85:
            egfr = rng.choice(EGFR_VALUES[:3]) if driver == "EGFR" else "wild-type"
        if rng.random() < 0.75:
            alk = "positive" if driver == "ALK" else "negative"
        if rng.random() < 0.6:
            kras = rng.choice(KRAS_VALUES[:3]) if driver == "KRAS" else "wild-type"
    if rng.random() < 0.75:
        pdl1 = rng.choice([0, 0, 1, 5, 10, 20, 30, 45, 50, 60, 75, 80, 90, 95])
    for name, val in (("EGFR", egfr), ("ALK", alk), ("KRAS", kras), ("PD-L1", pdl1)):
        if val is None and rng.random() < 0.25:
            pending.append(name)

    case = Case(case_id, template_id, side, lobe, histology, tumor, dims, prior, nodes_pos, nodes_neg, mets,
                met_sites, egfr, alk, kras, pdl1, pending, show_tnm_line=rng.random() < 0.5)
    case.distractors = rng.sample(DISTRACTORS, k=rng.randint(1, 3))
    return case


DISTRACTORS = [
    "History of treated prostate adenocarcinoma (2015), no evidence of recurrence.",
    "Incidental 0.8 cm simple hepatic cyst, benign.",
    "Small left pleural effusion; thoracentesis cytology negative for malignant cells.",
    "Calcified granuloma in the contralateral lung, unchanged, benign.",
    "Old healed fracture of the right 6th rib.",
    "Mother had lung cancer (molecular status unknown).",
    "Thyroid nodule 1.2 cm, recommend dedicated ultrasound.",
    "Coronary artery calcifications noted.",
    "Moderate centrilobular emphysema.",
    "Subcentimeter mediastinal lymph nodes, not enlarged by size criteria.",
]


# --------------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------------
HIST_TEXT = {
    0: {"adenocarcinoma": "Invasive adenocarcinoma", "squamous cell carcinoma": "Squamous cell carcinoma",
        "large cell carcinoma": "Large cell carcinoma", "adenosquamous carcinoma": "Adenosquamous carcinoma",
        "small cell carcinoma": "Small cell carcinoma"},
    1: {"adenocarcinoma": "Adenoca", "squamous cell carcinoma": "SqCC", "large cell carcinoma": "LCC",
        "adenosquamous carcinoma": "Adenosquamous ca", "small cell carcinoma": "SCLC"},
    2: {"adenocarcinoma": "Non-small cell carcinoma, favor adenocarcinoma (TTF-1 positive, p40 negative)",
        "squamous cell carcinoma": "Non-small cell carcinoma, favor squamous cell carcinoma (p40 positive, TTF-1 negative)",
        "large cell carcinoma": "Large cell carcinoma, null immunophenotype",
        "adenosquamous carcinoma": "Adenosquamous carcinoma (glandular and squamous components each >10%)",
        "small cell carcinoma": "Small cell carcinoma (synaptophysin positive, Ki-67 approximately 80%)"},
    3: {"adenocarcinoma": "malignant epithelial neoplasm consistent with primary pulmonary adenocarcinoma",
        "squamous cell carcinoma": "keratinizing carcinoma consistent with primary squamous cell carcinoma of lung",
        "large cell carcinoma": "poorly differentiated carcinoma, classified as large cell carcinoma",
        "adenosquamous carcinoma": "carcinoma with mixed glandular and squamous differentiation (adenosquamous carcinoma)",
        "small cell carcinoma": "high-grade neuroendocrine carcinoma, small cell type"},
}


def _hist(c: Case, v: int) -> str:
    h = HIST_TEXT[v][c.histology]
    if c.tumor.in_situ:
        h = {0: "Adenocarcinoma in situ", 1: "AIS", 2: "Adenocarcinoma in situ (non-mucinous), no invasive component",
             3: "adenocarcinoma in situ, purely lepidic, no invasion"}[v]
    elif c.tumor.minimally_invasive_adenocarcinoma:
        h = {0: "Minimally invasive adenocarcinoma", 1: "MIA",
             2: "Minimally invasive adenocarcinoma (invasive component <=0.5 cm)",
             3: "lepidic-predominant adenocarcinoma, minimally invasive (invasive focus <=5 mm)"}[v]
    return h


def _fmt_cm(x: float) -> str:
    return f"{x:.1f}"


def _size(c: Case, v: int) -> str:
    s, d = c.tumor.size_cm, c.dims
    if v == 0:
        out = f"Tumor size: {_fmt_cm(d[0])} x {_fmt_cm(d[1])} x {_fmt_cm(d[2])} cm"
    elif v == 1:
        out = f"{round(s * 10):d} mm spiculated mass"
    elif v == 2:
        out = f"measuring {_fmt_cm(s)} cm in greatest dimension"
    else:
        out = f"greatest diameter approx. {_fmt_cm(s)}cm"
    if c.prior_size_cm is not None:
        out += {0: f" (previously {_fmt_cm(c.prior_size_cm)} cm on prior CT)",
                1: f", up from {round(c.prior_size_cm * 10):d} mm",
                2: f"; on the prior study it measured {_fmt_cm(c.prior_size_cm)} cm",
                3: f" [prior exam: {_fmt_cm(c.prior_size_cm)} cm]"}[v]
    return out


def _loc(c: Case, v: int) -> str:
    return c.lobe if v == 0 else LOBE_ABBR[c.lobe]


NEG = {
    0: lambda x: f"No {x}.",
    1: lambda x: f"{x[0].upper() + x[1:]}: negative.",
    2: lambda x: f"There is no evidence of {x}.",
    3: lambda x: f"{x[0].upper() + x[1:]} absent.",
}


def _pleura(c: Case, v: int, nv: int) -> str:
    if c.tumor.visceral_pleura:
        return {0: "Visceral pleural invasion: present (PL1).", 1: "VPI+ (PL2).",
                2: "Tumor extends beyond the elastic layer of the visceral pleura.",
                3: "Visceral pleura breached by tumor."}[v]
    return {0: "Visceral pleural invasion: not identified.", 1: "VPI neg (PL0).",
            2: NEG[nv]("visceral pleural invasion"), 3: "Visceral pleura intact (PL0)."}[v]


def _structures(c: Case, v: int, nv: int, rng: random.Random) -> list[str]:
    out = []
    for s in c.tumor.invaded_structures:
        disp = rng.choice(T3_DISPLAY.get(s) or T4_DISPLAY[s])
        out.append({0: f"Direct invasion of the {disp}.", 1: f"{disp} invasion +.",
                    2: f"The tumor infiltrates the {disp}.", 3: f"{disp[0].upper() + disp[1:]}: involved by tumor."}[v])
    if not c.tumor.invaded_structures and rng.random() < 0.6:
        out.append(NEG[nv](rng.choice(["chest wall invasion", "mediastinal invasion", "invasion of the diaphragm"])))
    side_abbr = "R" if c.side == "right" else "L"
    if c.tumor.main_bronchus:
        out.append({0: f"Tumor extends into the {c.side} main bronchus; carina not involved.",
                    1: f"{side_abbr} mainstem bronchus involved, carina spared.",
                    2: f"Endobronchial extension into the {c.side} main bronchus without carinal involvement.",
                    3: f"{c.side} main bronchus: involved (carina free)."}[v])
    if c.tumor.atelectasis_or_pneumonitis:
        out.append({0: "Associated obstructive atelectasis extending to the hilar region.",
                    1: "Post-obstructive pneumonitis to hilum.",
                    2: "There is post-obstructive collapse of the involved lobe.",
                    3: "Obstructive atelectasis present."}[v])
    lobe_ab = LOBE_ABBR[c.lobe]
    if c.tumor.same_lobe_nodule:
        out.append({0: f"Separate 0.7 cm tumor nodule in the same lobe ({lobe_ab}).",
                    1: f"Satellite nodule, same lobe ({lobe_ab}), 6 mm.",
                    2: f"A separate tumor nodule is present within the {c.lobe}.",
                    3: f"Additional same-lobe tumor deposit ({lobe_ab})."}[v])
    if c.tumor.ipsilateral_other_lobe_nodule:
        other = rng.choice([lb for lb in LOBES[c.side] if lb != c.lobe])
        out.append({0: f"Separate 0.9 cm tumor nodule in the {other} (different ipsilateral lobe).",
                    1: f"Add'l nodule {LOBE_ABBR[other]}, 9 mm, c/w metastasis.",
                    2: f"A second tumor nodule is identified in the {other}.",
                    3: f"Tumor nodule, {LOBE_ABBR[other]} (ipsilateral, separate lobe)."}[v])
    return out


def _nodes(c: Case, v: int) -> str:
    pos = [lab for _, lab in c.nodes_pos]
    neg = [lab for _, lab in c.nodes_neg]

    def st(lab: str) -> str:
        return lab if "supraclavicular" in lab else f"station {lab}"

    if v == 0:
        parts = [f"{st(lab)} 1/{2 + i}" for i, lab in enumerate(pos)] + [f"{st(lab)} 0/{3 + i}" for i, lab in enumerate(neg)]
        return f"Lymph nodes: {len(pos)}/{len(pos) + len(neg)} stations positive ({'; '.join(parts)})."
    if v == 1:
        if not pos:
            return f"EBUS-TBNA: all sampled stations negative ({', '.join(neg)})."
        n = f"; negative at {', '.join(neg)}" if neg else ""
        return f"EBUS-TBNA: positive for malignancy at {', '.join(pos)}{n}."
    if v == 2:
        if not pos:
            return f"All sampled lymph nodes ({', '.join(neg)}) are negative for metastatic carcinoma."
        return (f"Metastatic carcinoma is present in lymph node(s) {', '.join(st(x) for x in pos)}; "
                f"nodes {', '.join(neg)} are benign.")
    rows = [f"  LN {lab}: + (metastatic)" for lab in pos] + [f"  LN {lab}: - " for lab in neg]
    return "Nodal sampling:\n" + "\n".join(rows)


MET_TEXT = {
    "malignant pleural effusion": ["Pleural effusion with cytology positive for malignant cells.", "Malignant pleural effusion.",
                                   "The pleural fluid contains malignant epithelial cells.", "Pleural fluid cytology: malignant."],
    "pleural nodules": ["Multiple ipsilateral pleural nodules consistent with pleural metastases.", "Pleural mets (nodular).",
                        "There are pleural-based metastatic nodules.", "Pleural nodularity c/w metastatic disease."],
    "malignant pericardial effusion": ["Pericardial effusion, cytology positive for malignancy.", "Malignant pericardial eff.",
                                       "The pericardial fluid is positive for carcinoma.", "Pericardial fluid: malignant cells seen."],
    "contralateral nodule": ["1.1 cm nodule in the contralateral lung, consistent with metastasis.", "Contralat lung met 11 mm.",
                             "A metastatic nodule is present in the opposite lung.", "Opposite-lung nodule, biopsy: metastatic carcinoma."],
}
ORGAN_TEXT = {"brain": "brain", "liver": "liver", "adrenal": "left adrenal gland", "bone": "L2 vertebral body (bone)"}


def _mets(c: Case, v: int, nv: int) -> str:
    out = [MET_TEXT[s][v] for s in c.met_sites if s in MET_TEXT]
    for organ, n in c.mets.extrathoracic.items():
        o = ORGAN_TEXT[organ]
        if n == 1:
            out.append({0: f"Solitary metastasis in the {o}.", 1: f"Single {organ} met.",
                        2: f"There is a single metastatic lesion in the {o}.", 3: f"{o}: one metastatic deposit."}[v])
        else:
            out.append({0: f"{n} metastases in the {o}.", 1: f"Multiple ({n}) {organ} mets.",
                        2: f"There are {n} metastatic lesions in the {o}.", 3: f"{o}: {n} metastatic deposits."}[v])
    if not out:
        out.append({0: "No distant metastasis.", 1: "Brain MRI neg; no adrenal/liver/bone mets.",
                    2: NEG[nv]("distant metastatic disease"), 3: "Staging PET-CT: no extrathoracic disease."}[v])
    return " ".join(out)


def _bio(c: Case, v: int) -> list[str]:
    out = []
    egfr_txt = {
        0: {"exon 19 deletion": "EGFR: exon 19 deletion detected", "L858R": "EGFR: L858R mutation detected",
            "exon 20 insertion": "EGFR: exon 20 insertion detected", "wild-type": "EGFR: no mutation detected"},
        1: {"exon 19 deletion": "EGFR ex19del", "L858R": "EGFR L858R", "exon 20 insertion": "EGFR ex20ins", "wild-type": "EGFR WT"},
        2: {"exon 19 deletion": "NGS identified an EGFR exon 19 deletion",
            "L858R": "NGS identified an EGFR exon 21 L858R mutation",
            "exon 20 insertion": "NGS identified an EGFR exon 20 insertion",
            "wild-type": "No pathogenic EGFR variant was identified"},
        3: {"exon 19 deletion": "EGFR | p.E746_A750del (exon 19 del)", "L858R": "EGFR | p.L858R (exon 21)",
            "exon 20 insertion": "EGFR | exon 20 ins", "wild-type": "EGFR | negative"},
    }
    alk_txt = {0: {"positive": "ALK (D5F3) IHC: positive", "negative": "ALK (D5F3) IHC: negative"},
               1: {"positive": "ALK+", "negative": "ALK-"},
               2: {"positive": "An EML4-ALK fusion was detected", "negative": "ALK rearrangement was not detected by FISH"},
               3: {"positive": "ALK | rearranged", "negative": "ALK | not rearranged"}}
    kras_txt = {0: lambda k: f"KRAS: {k} mutation detected" if k != "wild-type" else "KRAS: wild type",
                1: lambda k: f"KRAS {k}" if k != "wild-type" else "KRAS WT",
                2: lambda k: f"A KRAS p.{k} variant was identified" if k != "wild-type" else "KRAS is wild-type",
                3: lambda k: f"KRAS | p.{k}" if k != "wild-type" else "KRAS | negative"}
    pd_txt = {0: lambda p: f"PD-L1 (22C3) TPS: {'<1' if p == 0 else p}%",
              1: lambda p: f"PD-L1 {'<1' if p == 0 else p}%",
              2: lambda p: f"PD-L1 expression by 22C3 shows a tumor proportion score of {'less than 1' if p == 0 else p}%",
              3: lambda p: f"PD-L1 (TPS) | {'<1%' if p == 0 else str(p) + ' %'}"}
    if c.egfr:
        out.append(egfr_txt[v][c.egfr])
    if c.alk:
        out.append(alk_txt[v][c.alk])
    if c.kras:
        out.append(kras_txt[v](c.kras))
    if c.pdl1 is not None:
        out.append(pd_txt[v](c.pdl1))
    for p in c.pending:
        out.append({0: f"{p}: pending", 1: f"{p} pend.", 2: f"{p} testing has been sent and is pending",
                    3: f"{p} | result to follow"}[v])
    return out


def render(c: Case, include_tnm_line: bool, rng: random.Random) -> str:
    t = TEMPLATES[c.template_id]
    v, layout = t["v"], t["layout"]
    nv = v["neg"]
    hist = _hist(c, v["hist"])
    loc = _loc(c, v["loc"])
    size = _size(c, v["size"])
    tfeat = [_pleura(c, v["pleura"], nv)] + _structures(c, v["struct"], nv, rng)
    nodes = _nodes(c, v["nodes"])
    mets = _mets(c, v["mets"], nv)
    bio = _bio(c, v["bio"])
    distract = c.distractors
    tnm = None
    if include_tnm_line:
        gold = stage_from_features(c.tumor, [g for g, _ in c.nodes_pos], c.mets)
        tnm = {0: f"pTNM (AJCC 8th): p{gold['T']} p{gold['N']} c{gold['M']}", 1: f"TNM {gold['T']}{gold['N']}{gold['M']}",
               2: f"Pathologic stage classification: {gold['T']}, {gold['N']}, {gold['M']}",
               3: f"T={gold['T']} / N={gold['N']} / M={gold['M']}"}[layout]

    if layout == 0:
        lines = [SYNTHETIC_BANNER, "CLINICAL HISTORY: " + " ".join(distract[:1]), "",
                 "CT CHEST/ABDOMEN: " + f"{loc.capitalize() if loc.islower() else loc} mass, {size}. " + " ".join(distract[1:]),
                 "STAGING: " + mets, "", "PATHOLOGY:", f"  Diagnosis: {hist}", "  " + " ".join(tfeat), "  " + nodes.replace("\n", "\n  "),
                 "", "MOLECULAR / IHC:"] + [f"  - {b}" for b in bio]
        if tnm:
            lines += ["", tnm]
    elif layout == 1:
        para = (f"Synthetic case. {hist} of the {loc}, {size}. {' '.join(tfeat)} {nodes} {mets} "
                f"{'; '.join(bio)}{'.' if bio else ''} Other: {' '.join(distract)}")
        lines = [SYNTHETIC_BANNER, para]
        if tnm:
            lines.append(tnm)
    elif layout == 2:
        lines = [SYNTHETIC_BANNER, f"Site: {loc}", f"Histology: {hist}", f"Size: {size}",
                 "Local extent: " + " ".join(tfeat), "Nodes: " + nodes.replace("\n", " "), "Distant: " + mets,
                 "Biomarkers: " + ("; ".join(bio) if bio else "not reported"), "Incidental: " + " ".join(distract)]
        if tnm:
            lines.append(tnm)
    else:
        lines = [SYNTHETIC_BANNER, "## Findings", f"* Primary: {loc}, {size}", f"* Final diagnosis - {hist}"]
        lines += [f"* {x}" for x in tfeat] + [nodes, f"* Metastatic work-up: {mets}", "## Ancillary studies"]
        lines += [f"| {b} |" if "|" in b else f"* {b}" for b in bio] + ["## Other"] + [f"* {d}" for d in distract]
        if tnm:
            lines.append(f"> {tnm}")
    return "\n".join(lines)


def gold_extraction(c: Case, include_tnm_line: bool) -> dict:
    gold = stage_from_features(c.tumor, [g for g, _ in c.nodes_pos], c.mets)
    return {
        "histology": c.histology,
        "tumor_size_cm": c.tumor.size_cm,
        "T": gold["T"] if include_tnm_line else None,
        "N": gold["N"] if include_tnm_line else None,
        "M": gold["M"] if include_tnm_line else None,
        "EGFR": c.egfr,
        "ALK": c.alk,
        "KRAS": c.kras,
        "PD_L1": c.pdl1,
    }


def gold_reasoning(c: Case) -> tuple[str, dict]:
    tf = c.tumor
    gold = stage_from_features(tf, [g for g, _ in c.nodes_pos], c.mets)
    steps = []
    if tf.in_situ:
        steps.append("Primary tumor: adenocarcinoma in situ -> Tis.")
    elif tf.minimally_invasive_adenocarcinoma:
        steps.append("Primary tumor: minimally invasive adenocarcinoma -> T1mi.")
    else:
        from src.staging.ajcc8 import t_from_size
        desc = [f"size {tf.size_cm} cm -> {t_from_size(tf.size_cm)}"]
        if tf.visceral_pleura:
            desc.append("visceral pleural invasion (T2 descriptor)")
        if tf.main_bronchus:
            desc.append("main bronchus involvement without carina (T2 descriptor)")
        if tf.atelectasis_or_pneumonitis:
            desc.append("obstructive atelectasis/pneumonitis (T2 descriptor)")
        for s in tf.invaded_structures:
            desc.append(f"invasion of {s} ({'T3' if s in T3_DISPLAY else 'T4'})")
        if tf.same_lobe_nodule:
            desc.append("separate nodule in same lobe (T3)")
        if tf.ipsilateral_other_lobe_nodule:
            desc.append("separate nodule in different ipsilateral lobe (T4)")
        steps.append(f"Primary tumor: {'; '.join(desc)}. Highest category -> {gold['T']}.")
    if c.nodes_pos:
        steps.append("Nodes: " + "; ".join(f"{lab} is {g}" for g, lab in c.nodes_pos) + f" -> {gold['N']}.")
    else:
        steps.append("Nodes: no positive regional nodes -> N0.")
    if gold["M"] == "M0":
        steps.append("Metastasis: none -> M0.")
    else:
        steps.append(f"Metastasis: {', '.join(c.met_sites)} -> {gold['M']}.")
    steps.append(f"Stage group (AJCC 8th): {gold['T']} {gold['N']} {gold['M']} -> stage {gold['stage']}.")
    return "\n".join(steps), gold


def generate(n_per_split: dict[str, int], seed: int = 13) -> dict[str, list[dict]]:
    """Generate extraction + staging examples. Each record holds both labels."""
    rng = random.Random(seed)
    out: dict[str, list[dict]] = {}
    for split, n in n_per_split.items():
        recs = []
        for i in range(n):
            tid = rng.choice(SPLIT_TEMPLATES[split])
            c = sample_case(rng, f"{split}-{i:05d}", tid)
            tnm_line = c.show_tnm_line
            text_extract = render(c, include_tnm_line=tnm_line, rng=random.Random(rng.random()))
            text_stage = render(c, include_tnm_line=False, rng=random.Random(rng.random()))
            reasoning, gold = gold_reasoning(c)
            recs.append({
                "case_id": c.case_id,
                "split": split,
                "template_id": tid,
                "synthetic": True,
                "report_extraction": text_extract,
                "extraction": gold_extraction(c, tnm_line),
                "report_staging": text_stage,
                "staging": gold,
                "staging_reasoning": reasoning,
                "latent": {"tumor": asdict(c.tumor), "nodes_pos": c.nodes_pos, "side": c.side,
                           "mets": asdict(c.mets), "met_sites": c.met_sites},
            })
        out[split] = recs
    return out


def write_jsonl(recs: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
