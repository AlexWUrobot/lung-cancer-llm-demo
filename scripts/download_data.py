"""Download PubMed abstracts and ClinicalTrials.gov records.

  python -m scripts.download_data            # search, save raw records + ID lists
  python -m scripts.download_data --from-ids # re-fetch exactly the committed ID lists (reproducible)
  python -m scripts.download_data --smoke    # 20 abstracts + 10 trials

Raw records go to data/raw/ (git-ignored). ID lists go to data/ids/ (committed).
"""

import argparse
import json
from pathlib import Path

import yaml

from src.data.fetch import RateLimiter, ct_fetch_ids, ct_search, ncbi_limiter, pubmed_fetch, pubmed_search


def _write(recs, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--from-ids", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))["data"]
    raw, ids_dir = Path(cfg["raw_dir"]), Path(cfg["ids_dir"])
    n_pm = 20 if args.smoke else cfg["pubmed"]["max_records"]
    n_ct = 10 if args.smoke else cfg["trials"]["max_records"]
    suffix = "_smoke" if args.smoke else ""

    lim = ncbi_limiter()
    if args.from_ids:
        pmids = (ids_dir / "pmids.txt").read_text().split()
    else:
        pc = cfg["pubmed"]
        per = max(2, n_pm // len(pc["topics"])) if args.smoke else pc["per_topic"]
        pmids = []
        for topic in pc["topics"]:
            for pid in pubmed_search(f"({topic}) AND {pc['base_filter']}", per, lim):
                if pid not in pmids:
                    pmids.append(pid)
        pmids = pmids[:n_pm]
    abstracts = pubmed_fetch(pmids, lim)
    _write(abstracts, raw / f"pubmed{suffix}.jsonl")
    print(f"PubMed: {len(pmids)} ids -> {len(abstracts)} abstracts with text")

    ct_lim = RateLimiter(0.8)
    if args.from_ids:
        trials = ct_fetch_ids((ids_dir / "nct_ids.txt").read_text().split(), ct_lim)
    else:
        trials = ct_search(cfg["trials"]["condition"], n_ct, ct_lim,
                           {"filter.advanced": cfg["trials"]["advanced_filter"]})
    _write(trials, raw / f"trials{suffix}.jsonl")
    print(f"ClinicalTrials.gov: {len(trials)} studies")

    if not args.from_ids and not args.smoke:
        ids_dir.mkdir(parents=True, exist_ok=True)
        (ids_dir / "pmids.txt").write_text("\n".join(a["pmid"] for a in abstracts) + "\n")
        (ids_dir / "nct_ids.txt").write_text("\n".join(t["nct_id"] for t in trials) + "\n")
        print(f"ID lists written to {ids_dir}/")


if __name__ == "__main__":
    main()
