"""Simplified AJCC/UICC 8th edition TNM staging for lung cancer (demo only).

Research/education only, not medical advice. A 9th edition (AJCC Version 9, 2025) exists;
this module intentionally implements the 8th edition because it is the most widely published
open-access reference. See docs/staging_table.md for the full table and sources.

Sources used to build and cross-check the tables below:
  [S1] Goldstraw P, et al. The IASLC Lung Cancer Staging Project: Proposals for Revision of the
       TNM Stage Groupings in the Forthcoming (Eighth) Edition of the TNM Classification for Lung
       Cancer. J Thorac Oncol. 2016;11(1):39-51. PMID 26762738. doi:10.1016/j.jtho.2015.09.009
       (primary source; full text not retrieved here, cited for provenance).
  [S2] Ye B, Zhao H. [Revision of the TNM Stage Grouping in the Forthcoming Eighth Edition of the
       TNM Classification for Lung Cancer]. Zhongguo Fei Ai Za Zhi. 2016;19(6):337-42.
       PMID 27335292, PMC6015190, CC BY 3.0. Table 1 (T/N/M descriptors), Table 2 (T x N/M grid).
  [S3] Validation of the 8th lung cancer TNM classification and clinical staging system in a German
       cohort of surgically resected patients. Innov Surg Sci. 2020. PMID 33506088, PMC7798301,
       CC BY 4.0. Table 2 (IA1-IIIB group definitions) used as an independent cross-check.
  [S4] Eberhardt WE, et al. M descriptors, 8th edition. J Thorac Oncol. 2015;10:1515-22. PMID 26536193.
  [S5] Asamura H, et al. N descriptors, 8th edition. J Thorac Oncol. 2015;10:1675-84. PMID 26709477.

Simplifications (documented, deliberate):
  * Only the categories below are modelled; TX/T0 with N+ and NX/MX combinations are "unstageable".
  * Part-solid nodule rules (solid-component size), multiple primary tumours, and pneumonic-type
    adenocarcinoma rules are not modelled.
  * Lymph node stations are reduced to ipsilateral/contralateral hilar, mediastinal, subcarinal,
    and supraclavicular/scalene groups.
"""

from __future__ import annotations

from dataclasses import dataclass, field

T_CATEGORIES = ["TX", "T0", "Tis", "T1mi", "T1a", "T1b", "T1c", "T2a", "T2b", "T3", "T4"]
N_CATEGORIES = ["NX", "N0", "N1", "N2", "N3"]
M_CATEGORIES = ["MX", "M0", "M1a", "M1b", "M1c"]
STAGES = ["Occult", "0", "IA1", "IA2", "IA3", "IB", "IIA", "IIB", "IIIA", "IIIB", "IIIC", "IVA", "IVB"]

# Ordering used to take the "highest" T when several descriptors apply.
_T_RANK = {t: i for i, t in enumerate(T_CATEGORIES)}

# [S2] Table 2: rows = T, columns = N0..N3 (for M0). Cross-checked against [S3] Table 2.
_STAGE_GRID_M0: dict[str, dict[str, str]] = {
    "T1a": {"N0": "IA1", "N1": "IIB", "N2": "IIIA", "N3": "IIIB"},
    "T1b": {"N0": "IA2", "N1": "IIB", "N2": "IIIA", "N3": "IIIB"},
    "T1c": {"N0": "IA3", "N1": "IIB", "N2": "IIIA", "N3": "IIIB"},
    "T2a": {"N0": "IB", "N1": "IIB", "N2": "IIIA", "N3": "IIIB"},
    "T2b": {"N0": "IIA", "N1": "IIB", "N2": "IIIA", "N3": "IIIB"},
    "T3": {"N0": "IIB", "N1": "IIIA", "N2": "IIIB", "N3": "IIIC"},
    "T4": {"N0": "IIIA", "N1": "IIIA", "N2": "IIIB", "N3": "IIIC"},
}

# Structures whose direct invasion makes a tumour T3 / T4 ([S2] Table 1).
T3_STRUCTURES = ("chest wall", "parietal pleura", "superior sulcus", "phrenic nerve", "parietal pericardium")
T4_STRUCTURES = (
    "mediastinum",
    "heart",
    "great vessels",
    "carina",
    "recurrent laryngeal nerve",
    "trachea",
    "esophagus",
    "vertebral body",
    "diaphragm",
)


def t_from_size(size_cm: float) -> str:
    """Size-only T category ([S2] Table 1). Boundaries are 'greater than / at most'."""
    if size_cm <= 0:
        raise ValueError("size must be positive")
    if size_cm <= 1:
        return "T1a"
    if size_cm <= 2:
        return "T1b"
    if size_cm <= 3:
        return "T1c"
    if size_cm <= 4:
        return "T2a"
    if size_cm <= 5:
        return "T2b"
    if size_cm <= 7:
        return "T3"
    return "T4"


def max_t(*ts: str) -> str:
    return max(ts, key=lambda t: _T_RANK[t])


@dataclass
class TumorFeatures:
    """Primary-tumour descriptors needed to assign T."""

    size_cm: float | None = None
    in_situ: bool = False
    minimally_invasive_adenocarcinoma: bool = False
    # T2 descriptors
    main_bronchus: bool = False  # involves main bronchus, carina not involved
    visceral_pleura: bool = False
    atelectasis_or_pneumonitis: bool = False
    # T3 / T4 descriptors
    invaded_structures: list[str] = field(default_factory=list)
    same_lobe_nodule: bool = False
    ipsilateral_other_lobe_nodule: bool = False


def assign_t(f: TumorFeatures) -> str:
    """Assign T as the highest category implied by any descriptor ([S2] Table 1, note d)."""
    if f.in_situ:
        return "Tis"
    if f.minimally_invasive_adenocarcinoma:
        return "T1mi"
    candidates: list[str] = []
    has_t2_feature = f.main_bronchus or f.visceral_pleura or f.atelectasis_or_pneumonitis
    if f.size_cm is not None:
        candidates.append(t_from_size(f.size_cm))
    if has_t2_feature:
        # A T2 descriptor with size <=4 cm or unknown size -> T2a; >4 to 5 cm -> T2b.
        candidates.append("T2b" if (f.size_cm is not None and 4 < f.size_cm <= 5) else "T2a")
    if f.same_lobe_nodule or any(s in T3_STRUCTURES for s in f.invaded_structures):
        candidates.append("T3")
    if f.ipsilateral_other_lobe_nodule or any(s in T4_STRUCTURES for s in f.invaded_structures):
        candidates.append("T4")
    unknown = [s for s in f.invaded_structures if s not in T3_STRUCTURES + T4_STRUCTURES]
    if unknown:
        raise ValueError(f"unknown invaded structures: {unknown}")
    if not candidates:
        return "TX"
    return max_t(*candidates)


# Node groups. "Ipsilateral" / "contralateral" are relative to the primary tumour side.
N1_GROUPS = ("ipsilateral hilar", "ipsilateral peribronchial", "ipsilateral intrapulmonary")
N2_GROUPS = ("ipsilateral mediastinal", "subcarinal")
N3_GROUPS = ("contralateral mediastinal", "contralateral hilar", "supraclavicular", "scalene")


def assign_n(involved_groups: list[str] | None) -> str:
    """Assign N from involved node groups ([S2] Table 1, [S5]). None means not assessed (NX)."""
    if involved_groups is None:
        return "NX"
    bad = [g for g in involved_groups if g not in N1_GROUPS + N2_GROUPS + N3_GROUPS]
    if bad:
        raise ValueError(f"unknown node groups: {bad}")
    if any(g in N3_GROUPS for g in involved_groups):
        return "N3"
    if any(g in N2_GROUPS for g in involved_groups):
        return "N2"
    if any(g in N1_GROUPS for g in involved_groups):
        return "N1"
    return "N0"


@dataclass
class MetastasisFeatures:
    assessed: bool = True
    contralateral_lung_nodule: bool = False
    pleural_or_pericardial_disease: bool = False  # nodules or malignant effusion
    # Extrathoracic metastases: organ -> number of lesions in that organ
    extrathoracic: dict[str, int] = field(default_factory=dict)


def assign_m(f: MetastasisFeatures) -> str:
    """Assign M ([S2] Table 1, [S4]).

    M1c: multiple extrathoracic metastases in one or several organs.
    M1b: a single extrathoracic metastasis in a single organ.
    M1a: intrathoracic (contralateral lobe nodule, pleural/pericardial nodules or malignant effusion).
    """
    if not f.assessed:
        return "MX"
    lesions = sum(f.extrathoracic.values())
    if lesions >= 2:
        return "M1c"
    if lesions == 1:
        return "M1b"
    if f.contralateral_lung_nodule or f.pleural_or_pericardial_disease:
        return "M1a"
    return "M0"


def stage_group(t: str, n: str, m: str) -> str | None:
    """Map (T, N, M) to an 8th-edition stage group. Returns None when unstageable in this demo."""
    for value, allowed in ((t, T_CATEGORIES), (n, N_CATEGORIES), (m, M_CATEGORIES)):
        if value not in allowed:
            raise ValueError(f"invalid category {value!r}")
    if m == "MX":
        return None
    if m == "M1c":
        return "IVB"
    if m in ("M1a", "M1b"):
        return "IVA"
    # M0 from here on
    if n == "NX":
        return None
    if t == "TX":
        return "Occult" if n == "N0" else None
    if t == "T0":
        return None
    if t == "Tis":
        return "0" if n == "N0" else None
    if t == "T1mi":
        # [S1]/[S2]: T1mi N0 M0 is stage IA1 (T1mi is otherwise grouped with T1a).
        return "IA1" if n == "N0" else _STAGE_GRID_M0["T1a"][n]
    return _STAGE_GRID_M0[t][n]


def stage_from_features(tumor: TumorFeatures, nodes: list[str] | None, mets: MetastasisFeatures) -> dict:
    t, n, m = assign_t(tumor), assign_n(nodes), assign_m(mets)
    return {"T": t, "N": n, "M": m, "stage": stage_group(t, n, m)}
