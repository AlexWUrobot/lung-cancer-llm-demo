from src.data.synth import generate
from src.rlvr.staging_task import make_trl_reward_func, parse_output, staging_reward
from src.staging.rule_parser import predict_stage

GOLD = {"T": "T2a", "N": "N2", "M": "M0", "stage": "IIIA"}
GOOD = "<reasoning>3.4 cm with VPI -> T2a; station 7 -> N2; no mets.</reasoning>\nT: T2a\nN: N2\nM: M0\nStage: IIIA"


def test_parse_and_full_reward():
    p = parse_output(GOOD)
    assert p == {"T": "T2a", "N": "N2", "M": "M0", "stage": "IIIA", "format_ok": True}
    r = staging_reward(GOOD, GOLD)
    assert r["total"] == 1.5


def test_partial_and_inconsistent():
    wrong_stage = GOOD.replace("Stage: IIIA", "Stage: IIB")
    r = staging_reward(wrong_stage, GOLD)
    assert r["stage"] == 0 and r["consistent"] == 0 and abs(r["total"] - 0.4) < 1e-9
    assert staging_reward("Stage: IIIA", GOLD)["total"] == 1.0  # correct but malformed: no format bonus
    assert staging_reward("", GOLD)["total"] == 0.0


def test_uses_last_answer_after_reasoning():
    txt = "<reasoning>Maybe Stage: IB?</reasoning>\nT: T2a\nN: N2\nM: M0\nStage: stage IIIA"
    assert parse_output(txt)["stage"] == "IIIA"


def test_trl_adapter_signature():
    f = make_trl_reward_func()
    out = f(prompts=["p", "p"], completions=[[{"role": "assistant", "content": GOOD}], "junk"],
            gold_T=["T2a"] * 2, gold_N=["N2"] * 2, gold_M=["M0"] * 2, gold_stage=["IIIA"] * 2, trainer_state=None)
    assert out == [1.5, 0.0]


def test_rule_parser_perfect_on_training_templates():
    recs = generate({"train": 200, "val": 1, "test": 1}, seed=11)["train"]
    assert all(predict_stage(r["report_staging"])["stage"] == r["staging"]["stage"] for r in recs)
