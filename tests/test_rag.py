import pytest

from src.eval.rag_metrics import citation_precision, citation_validity, split_sentences, strip_citations
from src.eval.retrieval_metrics import bootstrap_ci, mrr, ndcg_at_k, paired_bootstrap_p, recall_at_k
from src.rag.corpus import Doc, trial_text
from src.rag.generate import ABSTAIN_TOKEN, SYSTEM_PROMPT, build_messages, extract_citations
from src.rag.retrievers import BM25Retriever, rrf_fuse, tokenize


def test_tokenize_hyphen_variants():
    toks = tokenize("PD-L1 expression and the EGFR T790M")
    assert {"pd-l1", "pd", "l1", "pdl1", "egfr", "t790m"} <= set(toks)
    assert "the" not in toks


def test_rrf_fuse_matches_formula():
    a = [("d1", 9.0), ("d2", 5.0), ("d3", 1.0)]
    b = [("d3", 0.9), ("d1", 0.8)]
    fused = dict(rrf_fuse([a, b], k=60))
    assert fused["d1"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["d3"] == pytest.approx(1 / 63 + 1 / 61)
    assert fused["d2"] == pytest.approx(1 / 62)
    assert list(dict(rrf_fuse([a, b], k=60)))[0] == "d1"


def test_bm25_finds_keyword_doc():
    docs = [Doc("PMID:1", "Osimertinib in EGFR NSCLC", "FLAURA trial results", "pubmed"),
            Doc("PMID:2", "Lung screening", "low-dose CT reduced mortality", "pubmed"),
            Doc("NCT00000001", "SBRT trial", "stereotactic radiotherapy", "ctgov")]
    assert BM25Retriever(docs).search("low-dose CT screening", k=1)[0][0] == "PMID:2"


def test_retrieval_metrics():
    ranked = ["a", "b", "c", "d", "e"]
    assert recall_at_k(ranked, {"b", "z"}, 5) == 0.5
    assert mrr(ranked, {"c"}) == pytest.approx(1 / 3)
    assert ndcg_at_k(ranked, {"a"}, 5) == 1.0
    assert ndcg_at_k(["x", "a"], {"a"}, 5) == pytest.approx(1 / 1.5849625, rel=1e-6)
    assert mrr(ranked, {"z"}) == 0.0
    lo, hi = bootstrap_ci([1.0, 0.0, 1.0, 1.0])
    assert 0.0 <= lo <= 0.75 <= hi <= 1.0
    assert paired_bootstrap_p([1, 1, 1, 1], [1, 1, 1, 1]) == 1.0


def test_citation_parsing_and_metrics():
    text = "PFS improved [PMID:123]. OS too [PMID: 456; NCT01234567]. Again [PMID:123]."
    assert extract_citations(text) == ["PMID:123", "PMID:456", "NCT01234567"]
    assert citation_validity(["PMID:123", "PMID:999"], ["PMID:123"]) == 0.5
    assert citation_precision(["PMID:123"], {"PMID:123"}) == 1.0
    assert citation_validity([], ["PMID:1"]) is None
    assert strip_citations("OS improved [PMID:123].") == "OS improved ."
    assert len(split_sentences("First claim [PMID:1]. Second claim (HR 0.8). Third.")) == 3


def test_prompt_contains_rules_and_ids():
    msgs = build_messages("q?", [{"doc_id": "PMID:42", "title": "T", "text": "body " * 1000}], max_chars=100)
    assert ABSTAIN_TOKEN in SYSTEM_PROMPT and "not medical advice" in SYSTEM_PROMPT
    assert "[PMID:42] T" in msgs[1]["content"] and len(msgs[1]["content"]) < 600


def test_trial_text():
    t = trial_text({"summary": "S", "phases": ["PHASE3"], "interventions": ["Drug"], "conditions": []})
    assert "Phase: PHASE3" in t and "Interventions: Drug" in t
