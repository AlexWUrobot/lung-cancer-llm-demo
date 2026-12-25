"""Evaluate RAG answers: citation correctness, NLI faithfulness, abstention accuracy.

  --smoke : 0.5B model, 3 answerable + 2 unanswerable questions (pipeline check only)
  --full  : configured generator (1.5B), all 30 answerable + 10 unanswerable questions
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from src.eval.rag_metrics import NLIFaithfulness, citation_precision, citation_validity
from src.llm import load_causal_lm, pick_device
from src.rag.corpus import load_corpus
from src.rag.generate import RagAnswerer
from src.rag.retrievers import RetrievalPipeline


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 4) if xs else None


def evaluate(answers, golds, answerable_flags, nli) -> dict:
    rows = []
    for a, gold, answerable in zip(answers, golds, answerable_flags, strict=True):
        passages = {p["doc_id"]: f"{p['title']}. {p['text']}" for p in a.passages}
        faith = nli.score(a.answer, passages) if not a.abstained else {"faithfulness": None}
        rows.append({
            "question": a.question, "answerable": answerable, "abstained": a.abstained,
            "abstain_reason": a.abstain_reason, "top_score": round(a.top_score, 4), "answer": a.answer,
            "citations": a.citations, "context_ids": a.context_ids, "gold": sorted(gold),
            "citation_validity": citation_validity(a.citations, a.context_ids),
            "citation_precision": citation_precision(a.citations, gold) if answerable else None,
            "cites_any_gold": (any(c in gold for c in a.citations) if answerable and not a.abstained else None),
            "has_citation": bool(a.citations) if not a.abstained else None,
            "faithfulness": faith["faithfulness"],
        })
    ans = [r for r in rows if r["answerable"]]
    un = [r for r in rows if not r["answerable"]]
    correct = [(not r["abstained"]) if r["answerable"] else r["abstained"] for r in rows]
    summary = {
        "n_answerable": len(ans), "n_unanswerable": len(un),
        "abstention_accuracy": round(float(np.mean(correct)), 4),
        "answer_rate_on_answerable": _mean([0.0 if r["abstained"] else 1.0 for r in ans]),
        "abstain_rate_on_unanswerable": _mean([1.0 if r["abstained"] else 0.0 for r in un]),
        "citation_validity": _mean([r["citation_validity"] for r in rows]),
        "citation_precision_vs_gold": _mean([r["citation_precision"] for r in ans]),
        "answers_citing_a_gold_doc": _mean([None if r["cites_any_gold"] is None else float(r["cites_any_gold"]) for r in ans]),
        "answers_with_any_citation": _mean([None if r["has_citation"] is None else float(r["has_citation"]) for r in rows]),
        "faithfulness_nli": _mean([r["faithfulness"] for r in rows]),
    }
    return {"summary": summary, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    device = pick_device()
    ans_q = [json.loads(x) for x in open("data/eval/retrieval_eval.jsonl")]
    un_q = [json.loads(x) for x in open("data/eval/rag_unanswerable.jsonl")]
    if args.smoke:
        ans_q, un_q = ans_q[:3], un_q[:2]
    model_name = cfg["models"]["generator_small" if args.smoke else "generator"]
    out_path = Path(args.out or f"results/rag_eval{'_smoke' if args.smoke else ''}.json")

    docs = load_corpus(cfg["data"]["raw_dir"])
    pipe = RetrievalPipeline(docs, cfg, device=device, index_dir=cfg["rag"]["index_dir"])
    model, tok = load_causal_lm(model_name, device)
    rag = RagAnswerer(pipe, model, tok, cfg)
    nli = NLIFaithfulness(cfg["models"]["nli"], device=device)

    questions = [q["question"] for q in ans_q + un_q]
    golds = [set(q["relevant"]) for q in ans_q] + [set() for _ in un_q]
    flags = [True] * len(ans_q) + [False] * len(un_q)
    report = {"model": model_name, "device": device, "smoke": args.smoke,
              "abstain_threshold": cfg["rag"]["abstain_threshold"], "settings": {}}
    for name, gate in (("gate+llm", True), ("llm_only", False)):
        t0 = time.time()
        answers = rag.answer_many(questions, use_gate=gate)
        res = evaluate(answers, golds, flags, nli)
        res["summary"]["seconds"] = round(time.time() - t0, 1)
        report["settings"][name] = res
        print(name, json.dumps(res["summary"], indent=1))
    # Retrieval-gate-only sweep (no LLM): abstain iff top reranker score < t.
    tops = [r["top_score"] for r in report["settings"]["llm_only"]["rows"]]
    report["gate_only_sweep"] = {
        str(t): round(float(np.mean([(s >= t) if f else (s < t) for s, f in zip(tops, flags, strict=True)])), 4)
        for t in (0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99)}
    print("gate-only abstention accuracy by threshold:", report["gate_only_sweep"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print("saved", out_path)


if __name__ == "__main__":
    main()
