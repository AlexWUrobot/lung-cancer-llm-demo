import re

import pytest

from src.data.synth import (
    EXTRACTION_FIELDS,
    SPLIT_TEMPLATES,
    SYNTHETIC_BANNER,
    TEMPLATES,
    generate,
)
from src.staging.ajcc8 import STAGES


@pytest.fixture(scope="module")
def data():
    return generate({"train": 300, "val": 80, "test": 80}, seed=7)


def test_deterministic():
    a = generate({"train": 20, "val": 5, "test": 5}, seed=1)
    b = generate({"train": 20, "val": 5, "test": 5}, seed=1)
    assert a == b


def test_template_split_disjoint(data):
    used = {s: {r["template_id"] for r in recs} for s, recs in data.items()}
    assert used["train"].isdisjoint(used["val"])
    assert used["train"].isdisjoint(used["test"])
    assert used["val"].isdisjoint(used["test"])
    for s in used:
        assert used[s] <= set(SPLIT_TEMPLATES[s])


def test_heldout_phrasing_only_in_eval_templates():
    for t in TEMPLATES.values():
        if t["split"] == "train":
            assert t["layout"] != 3
            assert all(v != 3 for v in t["v"].values())


def test_records_are_marked_synthetic(data):
    for recs in data.values():
        for r in recs:
            assert r["synthetic"] is True
            assert r["report_extraction"].startswith(SYNTHETIC_BANNER)
            assert r["report_staging"].startswith(SYNTHETIC_BANNER)


def test_extraction_schema(data):
    for recs in data.values():
        for r in recs:
            assert list(r["extraction"]) == EXTRACTION_FIELDS
            pd = r["extraction"]["PD_L1"]
            assert pd is None or (isinstance(pd, int) and 0 <= pd <= 100)


def test_staging_labels_valid_and_text_has_no_answer(data):
    for recs in data.values():
        for r in recs:
            assert r["staging"]["stage"] in STAGES
            txt = r["report_staging"]
            assert "TNM" not in txt and "stage" not in txt.lower()
            assert r["staging_reasoning"].endswith(f"stage {r['staging']['stage']}.")


def test_tnm_line_matches_gold_when_present(data):
    for recs in data.values():
        for r in recs:
            ex = r["extraction"]
            if ex["T"] is not None:
                assert ex["T"] == r["staging"]["T"]
                assert ex["N"] == r["staging"]["N"] and ex["M"] == r["staging"]["M"]


def test_contains_negations_missing_and_distractors(data):
    txt = "\n".join(r["report_extraction"] for r in data["train"])
    assert re.search(r"\bNo \w+", txt)
    assert "pending" in txt or "pend." in txt
    assert "cytology negative for malignant cells" in txt
    nulls = sum(v is None for r in data["train"] for v in r["extraction"].values())
    assert nulls > 0


def test_stage_coverage(data):
    stages = {r["staging"]["stage"] for r in data["train"]}
    assert {"IA1", "IB", "IIB", "IIIA", "IIIB", "IVA", "IVB"} <= stages
