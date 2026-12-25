import json

from src.data.synth import EXTRACTION_FIELDS, generate
from src.sft.extraction import SYSTEM_PROMPT, field_scores, normalize, parse_json, target_json, to_sft_example


def test_parse_json_variants():
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('```json\n{"a": null}\n```') == {"a": None}
    assert parse_json('Here you go: {"a": 2} thanks') == {"a": 2}
    assert parse_json("not json") is None
    assert parse_json('{"a": 1,}') is None
    assert parse_json("[1, 2]") is None


def test_normalize():
    assert normalize("tumor_size_cm", "3.20 cm") == 3.2
    assert normalize("PD_L1", "<1%") == 0
    assert normalize("PD_L1", "45 %") == 45
    assert normalize("T", "pT2a") == "T2a"
    assert normalize("M", "cM0") == "M0"
    assert normalize("EGFR", "Wild type") == "wild-type"
    assert normalize("EGFR", "l858r") == "L858R"
    assert normalize("KRAS", "p.G12C") == "G12C"
    assert normalize("ALK", "Positive") == "positive"
    assert normalize("histology", "pending") is None


def test_field_scores_counts_wrong_value_as_fp_and_fn():
    gold = [{f: None for f in EXTRACTION_FIELDS} | {"histology": "adenocarcinoma", "PD_L1": 50}]
    pred = [{f: None for f in EXTRACTION_FIELDS} | {"histology": "squamous cell carcinoma", "PD_L1": 50, "ALK": "negative"}]
    s = field_scores(pred, gold)
    assert s["histology"]["f1"] == 0.0 and s["PD_L1"]["f1"] == 1.0
    assert s["ALK"]["precision"] == 0.0 and s["ALK"]["support"] == 0
    assert s["valid_json_rate"] == 1.0 and s["all_fields_exact"] == 0.0
    s2 = field_scores([None], gold)
    assert s2["valid_json_rate"] == 0.0 and s2["histology"]["recall"] == 0.0


def test_gold_target_roundtrip_scores_perfect():
    recs = generate({"train": 30, "val": 1, "test": 1}, seed=3)["train"]
    preds = [parse_json(target_json(r["extraction"])) for r in recs]
    s = field_scores(preds, [r["extraction"] for r in recs])
    assert s["all_fields_exact"] == 1.0 and s["valid_json_rate"] == 1.0


def test_sft_example_format():
    rec = generate({"train": 1, "val": 1, "test": 1}, seed=3)["train"][0]
    ex = to_sft_example(rec)
    assert ex["prompt"][0]["content"] == SYSTEM_PROMPT and ex["prompt"][1]["role"] == "user"
    assert ex["completion"][0]["role"] == "assistant"
    assert list(json.loads(ex["completion"][0]["content"])) == EXTRACTION_FIELDS
