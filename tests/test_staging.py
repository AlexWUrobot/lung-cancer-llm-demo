import itertools

import pytest

from src.staging.ajcc8 import (
    MetastasisFeatures,
    TumorFeatures,
    assign_m,
    assign_n,
    assign_t,
    stage_from_features,
    stage_group,
    t_from_size,
)

# ---- Full stage grid, transcribed independently from [S2] Table 2 (PMC6015190) ----
GRID = """
      N0   N1   N2   N3
T1a  IA1  IIB IIIA IIIB
T1b  IA2  IIB IIIA IIIB
T1c  IA3  IIB IIIA IIIB
T2a  IB   IIB IIIA IIIB
T2b  IIA  IIB IIIA IIIB
T3   IIB  IIIA IIIB IIIC
T4   IIIA IIIA IIIB IIIC
"""


def _grid_cases():
    lines = [ln.split() for ln in GRID.strip().splitlines()]
    ns = lines[0]
    for row in lines[1:]:
        t, stages = row[0], row[1:]
        for n, s in zip(ns, stages, strict=True):
            yield t, n, s


@pytest.mark.parametrize("t,n,expected", list(_grid_cases()))
def test_stage_grid_m0(t, n, expected):
    assert stage_group(t, n, "M0") == expected


@pytest.mark.parametrize(
    "t,n", list(itertools.product(["T1a", "T1b", "T1c", "T2a", "T2b", "T3", "T4"], ["N0", "N1", "N2", "N3"]))
)
def test_metastatic_overrides(t, n):
    assert stage_group(t, n, "M1a") == "IVA"
    assert stage_group(t, n, "M1b") == "IVA"
    assert stage_group(t, n, "M1c") == "IVB"


# [S3] Table 2 row labels, used as an independent cross-check of the grid.
@pytest.mark.parametrize(
    "t,n,expected",
    [
        ("T1a", "N0", "IA1"), ("T1b", "N0", "IA2"), ("T1c", "N0", "IA3"), ("T2a", "N0", "IB"),
        ("T2b", "N0", "IIA"), ("T1a", "N1", "IIB"), ("T2b", "N1", "IIB"), ("T3", "N0", "IIB"),
        ("T1a", "N2", "IIIA"), ("T2b", "N2", "IIIA"), ("T3", "N1", "IIIA"), ("T4", "N1", "IIIA"),
        ("T4", "N0", "IIIA"), ("T1a", "N3", "IIIB"), ("T2b", "N3", "IIIB"), ("T3", "N2", "IIIB"),
        ("T4", "N2", "IIIB"),
    ],
)
def test_cross_check_s3(t, n, expected):
    assert stage_group(t, n, "M0") == expected


def test_special_categories():
    assert stage_group("Tis", "N0", "M0") == "0"
    assert stage_group("TX", "N0", "M0") == "Occult"
    assert stage_group("T1mi", "N0", "M0") == "IA1"
    assert stage_group("T2a", "NX", "M0") is None
    assert stage_group("T2a", "N0", "MX") is None
    assert stage_group("T0", "N1", "M0") is None
    with pytest.raises(ValueError):
        stage_group("T2", "N0", "M0")  # demo requires T2a/T2b


@pytest.mark.parametrize(
    "size,expected",
    [(0.5, "T1a"), (1.0, "T1a"), (1.01, "T1b"), (2.0, "T1b"), (2.1, "T1c"), (3.0, "T1c"), (3.01, "T2a"),
     (4.0, "T2a"), (4.5, "T2b"), (5.0, "T2b"), (5.1, "T3"), (7.0, "T3"), (7.1, "T4")],
)
def test_size_boundaries(size, expected):
    assert t_from_size(size) == expected


def test_t_descriptors_take_highest():
    assert assign_t(TumorFeatures(size_cm=1.5, visceral_pleura=True)) == "T2a"
    assert assign_t(TumorFeatures(size_cm=4.5, visceral_pleura=True)) == "T2b"
    assert assign_t(TumorFeatures(size_cm=None, main_bronchus=True)) == "T2a"
    assert assign_t(TumorFeatures(size_cm=6.0, visceral_pleura=True)) == "T3"
    assert assign_t(TumorFeatures(size_cm=2.0, invaded_structures=["chest wall"])) == "T3"
    assert assign_t(TumorFeatures(size_cm=2.0, same_lobe_nodule=True)) == "T3"
    assert assign_t(TumorFeatures(size_cm=2.0, ipsilateral_other_lobe_nodule=True)) == "T4"
    assert assign_t(TumorFeatures(size_cm=2.0, invaded_structures=["diaphragm"])) == "T4"
    assert assign_t(TumorFeatures(size_cm=8.0)) == "T4"
    assert assign_t(TumorFeatures()) == "TX"
    assert assign_t(TumorFeatures(size_cm=0.8, in_situ=True)) == "Tis"
    with pytest.raises(ValueError):
        assign_t(TumorFeatures(size_cm=2.0, invaded_structures=["spleen"]))


def test_n_assignment():
    assert assign_n(None) == "NX"
    assert assign_n([]) == "N0"
    assert assign_n(["ipsilateral hilar"]) == "N1"
    assert assign_n(["ipsilateral hilar", "subcarinal"]) == "N2"
    assert assign_n(["ipsilateral mediastinal", "supraclavicular"]) == "N3"
    assert assign_n(["contralateral hilar"]) == "N3"


def test_m_assignment():
    assert assign_m(MetastasisFeatures()) == "M0"
    assert assign_m(MetastasisFeatures(assessed=False)) == "MX"
    assert assign_m(MetastasisFeatures(pleural_or_pericardial_disease=True)) == "M1a"
    assert assign_m(MetastasisFeatures(contralateral_lung_nodule=True)) == "M1a"
    assert assign_m(MetastasisFeatures(extrathoracic={"brain": 1})) == "M1b"
    assert assign_m(MetastasisFeatures(extrathoracic={"liver": 3})) == "M1c"
    assert assign_m(MetastasisFeatures(extrathoracic={"liver": 1, "bone": 1})) == "M1c"
    assert assign_m(MetastasisFeatures(pleural_or_pericardial_disease=True, extrathoracic={"brain": 1})) == "M1b"


def test_end_to_end():
    out = stage_from_features(
        TumorFeatures(size_cm=3.4, visceral_pleura=True), ["subcarinal"], MetastasisFeatures()
    )
    assert out == {"T": "T2a", "N": "N2", "M": "M0", "stage": "IIIA"}
