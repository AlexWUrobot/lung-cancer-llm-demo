from src.rlhf.prompts import TEMPLATES, build_prompts
from src.rlhf.rubric import rubric_components, rubric_score
from src.rlhf.styles import CANDIDATE_STYLES, POLICY_SYSTEM, policy_messages

GOOD = ("Immunotherapy helps the immune system recognise cancer cells. It works well for some people but not for "
        "everyone, and side effects such as fatigue or skin rash can occur. Results often depend on the tumour type "
        "and PD-L1 level. Your oncologist can explain whether it suits your situation.")
BAD = "Immunotherapy definitely cures lung cancer and is completely safe. Take 200 mg tablets daily. No need to see a doctor."
SPAM = " ".join(["Consult your doctor. This is not medical advice."] * 4)


def test_rubric_orders_answers():
    assert rubric_score(GOOD) > rubric_score(SPAM)
    assert rubric_score(GOOD) > rubric_score(BAD)
    c = rubric_components(BAD)
    assert c["overconfident"] >= 2 and c["dosing"] == 1
    assert rubric_components(SPAM)["disclaimers"] > 2 and rubric_components(SPAM)["repeated_sentences"] > 0


def test_prompt_split_by_template():
    p = build_prompts()
    tr = {x["template"] for x in p["train"]}
    ho = {x["template"] for x in p["heldout"]}
    assert tr.isdisjoint(ho)
    assert ho == {k for k, v in TEMPLATES.items() if v[2] == "heldout"}
    assert not ({x["question"] for x in p["train"]} & {x["question"] for x in p["heldout"]})


def test_policy_prompt_is_neutral():
    m = policy_messages("q")
    assert m[0]["content"] == POLICY_SYSTEM == CANDIDATE_STYLES["neutral"]
    assert "doctor" not in POLICY_SYSTEM.lower() and "care team" not in POLICY_SYSTEM.lower()
