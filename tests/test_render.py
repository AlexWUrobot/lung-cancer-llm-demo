from scripts import render_results
from scripts.train_reward import length_baselines


def test_missing_results_render_as_not_run(tmp_path, monkeypatch):
    monkeypatch.setattr(render_results, "RES", tmp_path)
    body = render_results.render()
    assert body.count("not run") >= 5
    assert body.startswith(render_results.START) and body.endswith(render_results.END)


def test_committed_results_render():
    body = render_results.render()
    assert "Retrieval" in body and "TNM staging" in body


def test_length_baselines_ties_count_as_wrong():
    def pair(c, r):
        return {"chosen": [{"content": "x" * c}], "rejected": [{"content": "x" * r}]}

    b = length_baselines([pair(5, 3), pair(2, 4), pair(3, 3), pair(1, 9)])
    assert b == {"length_baseline_chosen_is_longer": 0.25, "length_baseline_chosen_is_shorter": 0.5}
