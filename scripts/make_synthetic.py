"""Generate synthetic reports (train/val/test split by template). Output is git-ignored."""

import argparse
import collections
import json
from pathlib import Path

import yaml

from src.data.synth import generate, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--samples", type=int, default=0, help="also write N examples per split to data/samples/")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    sc = cfg["synthetic"]
    n = sc["smoke_n_per_split"] if args.smoke else sc["n_per_split"]
    data = generate(n, seed=cfg["seed"])
    out = Path(sc["out_dir"] + ("_smoke" if args.smoke else ""))
    for split, recs in data.items():
        write_jsonl(recs, out / f"{split}.jsonl")
        stages = collections.Counter(r["staging"]["stage"] for r in recs)
        print(f"{split}: {len(recs)} records, templates={sorted({r['template_id'] for r in recs})}")
        print("  stage distribution:", dict(sorted(stages.items())))
        if args.samples:
            write_jsonl(recs[: args.samples], Path("data/samples") / f"{split}_sample.jsonl")
    print(json.dumps(data["test"][0], indent=1)[:3000])


if __name__ == "__main__":
    main()
