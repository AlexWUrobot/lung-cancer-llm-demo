"""Evaluate base / LoRA / QLoRA on the held-out-template test split of task 2.

  python -m scripts.eval_extraction --smoke             # 0.5B base + smoke adapters, 8 examples
  python -m scripts.eval_extraction --full              # 1.5B base, LoRA, QLoRA on 300 test reports
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from src.data.synth import read_jsonl
from src.llm import chat, load_causal_lm, pick_device
from src.sft.extraction import build_messages, field_scores, parse_json


def run(model_name, adapter, quant_4bit, recs, device, batch_size):
    model, tok = load_causal_lm(model_name, device, quant_4bit=quant_4bit, adapter=adapter)
    t0 = time.time()
    outs = chat(model, tok, [build_messages(r["report_extraction"]) for r in recs], max_new_tokens=160,
                batch_size=batch_size)
    secs = time.time() - t0
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return outs, secs


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    sc = cfg["sft"]
    run_cfg = sc["smoke" if args.smoke else "full"]
    suffix = "_smoke" if args.smoke else ""
    device = pick_device()
    model_name = cfg["models"][run_cfg["model"]]
    recs = read_jsonl(Path(cfg["synthetic"]["out_dir"] + suffix) / f"{args.split}.jsonl")[: run_cfg["n_eval"]]
    golds = [r["extraction"] for r in recs]
    systems = {"base": (None, False)}
    for method in ("lora", "qlora"):
        adapter = Path(sc["output_dir"]) / f"{method}{suffix}" / "adapter"
        if adapter.exists():
            if method == "qlora" and device != "cuda":
                print("QLoRA adapter found but no CUDA -> skipping QLoRA evaluation (4-bit base needs CUDA).")
                continue
            systems[method] = (str(adapter), method == "qlora")
        else:
            print(f"{method}: no adapter at {adapter} (train it first) -> not run")
    report = {"model": model_name, "split": args.split, "n": len(recs), "device": device, "smoke": args.smoke,
              "templates": sorted({r["template_id"] for r in recs}), "systems": {}}
    for name, (adapter, q4) in systems.items():
        outs, secs = run(model_name, adapter, q4, recs, device, batch_size=16 if device == "cuda" else 4)
        preds = [parse_json(o) for o in outs]
        scores = field_scores(preds, golds)
        scores["seconds"] = round(secs, 1)
        report["systems"][name] = {"scores": scores,
                                   "examples": [{"case_id": r["case_id"], "output": o, "gold": r["extraction"]}
                                                for r, o in zip(recs[:5], outs[:5], strict=True)]}
        print(name, json.dumps({k: v for k, v in scores.items() if not isinstance(v, dict)}),
              {f: scores[f]["f1"] for f in golds[0]})
    out = Path(f"results/extraction_eval{suffix}.json")
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print("saved", out)


if __name__ == "__main__":
    main()
