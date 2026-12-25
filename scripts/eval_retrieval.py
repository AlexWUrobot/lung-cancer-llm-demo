"""Compare BM25, dense, hybrid (RRF) and hybrid+rerank on data/eval/retrieval_eval.jsonl."""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from src.eval.retrieval_metrics import bootstrap_ci, mrr, ndcg_at_k, paired_bootstrap_p, recall_at_k
from src.rag.corpus import load_corpus
from src.rag.retrievers import RetrievalPipeline

METHODS = ["bm25", "dense", "hybrid", "hybrid_rerank"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="results/retrieval_eval.json")
    ap.add_argument("--smoke", action="store_true", help="3 questions on the smoke corpus (metrics meaningless)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    qs = [json.loads(x) for x in open("data/eval/retrieval_eval.jsonl")]
    suffix = "_smoke" if args.smoke else ""
    if args.smoke:
        qs = qs[:3]
    docs = load_corpus(cfg["data"]["raw_dir"], suffix)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = RetrievalPipeline(docs, cfg, device=device, index_dir=cfg["rag"]["index_dir"] + suffix)
    k = cfg["rag"]["top_k"]
    summary, per_q = {}, []
    for m in METHODS:
        t0 = time.time()
        rows = []
        for q in qs:
            ranked = [d for d, _ in pipe.search(q["question"], m, k=k)]
            rel = set(q["relevant"])
            rows.append({"qid": q["qid"], "method": m, "top5": ranked,
                         "recall@5": recall_at_k(ranked, rel, k), "mrr": mrr(ranked, rel, k),
                         "ndcg@5": ndcg_at_k(ranked, rel, k)})
        per_q += rows
        n = len(rows)
        summary[m] = {key: round(sum(r[key] for r in rows) / n, 4) for key in ("recall@5", "mrr", "ndcg@5")}
        summary[m]["sec_per_query"] = round((time.time() - t0) / n, 4)
        summary[m]["ndcg@5_95ci"] = [round(x, 3) for x in bootstrap_ci([r["ndcg@5"] for r in rows])]
        summary[m]["mrr_95ci"] = [round(x, 3) for x in bootstrap_ci([r["mrr"] for r in rows])]
    by = {m: [r for r in per_q if r["method"] == m] for m in METHODS}
    pvals = {f"{m}_vs_bm25": {key: round(paired_bootstrap_p([r[key] for r in by[m]], [r[key] for r in by["bm25"]]), 3)
                              for key in ("ndcg@5", "mrr")} for m in METHODS[1:]}
    out = {"paired_bootstrap_p": pvals, "n_questions": len(qs), "n_docs": len(docs), "device": device, "k": k, "smoke": args.smoke,
           "embedding": cfg["models"]["embedding"], "reranker": cfg["models"]["reranker"],
           "candidates_for_rerank": cfg["rag"]["candidates"], "summary": summary, "per_query": per_q}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"{'method':15s} recall@5    MRR  nDCG@5  s/query")
    for m, s in summary.items():
        print(f"{m:15s} {s['recall@5']:8.3f} {s['mrr']:6.3f} {s['ndcg@5']:7.3f} {s['sec_per_query']:8.3f}  nDCG CI {s['ndcg@5_95ci']}")
    print("paired bootstrap p-values vs BM25:", pvals)


if __name__ == "__main__":
    main()
