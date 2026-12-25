"""Build the FAISS dense index (BM25 is built in memory at load time; it is fast)."""

import argparse
import time

import torch
import yaml

from src.rag.corpus import load_corpus
from src.rag.retrievers import RetrievalPipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--smoke", action="store_true", help="use the smoke corpus (data/raw/*_smoke.jsonl)")
    ap.add_argument("--query", default="osimertinib first-line EGFR-mutated NSCLC overall survival")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    docs = load_corpus(cfg["data"]["raw_dir"], "_smoke" if args.smoke else "")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    pipe = RetrievalPipeline(docs, cfg, device=device,
                             index_dir=cfg["rag"]["index_dir"] + ("_smoke" if args.smoke else ""))
    print(f"{len(docs)} docs indexed on {device} in {time.time() - t0:.1f}s")
    for m in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        hits = pipe.search(args.query, m, k=3)
        print(f"[{m}]", [(d, round(s, 3), pipe.by_id[d].title[:60]) for d, s in hits])


if __name__ == "__main__":
    main()
