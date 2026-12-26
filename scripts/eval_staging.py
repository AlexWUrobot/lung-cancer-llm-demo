"""Evaluate task 3 on the test split: base LLM, GRPO-tuned LLM, and the rule baselines."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
import yaml

from src.data.synth import read_jsonl
from src.llm import chat, load_causal_lm, pick_device
from src.rlvr.staging_task import build_messages, parse_output, staging_reward
from src.staging.rule_parser import predict_stage


def score(preds: list[dict], golds: list[dict]) -> dict:
    n = len(golds)
    out = {f"{k}_acc": round(sum(p.get(k) == g[k] for p, g in zip(preds, golds, strict=True)) / n, 4)
           for k in ("T", "N", "M", "stage")}
    out["format_ok"] = round(sum(bool(p.get("format_ok", True)) for p in preds) / n, 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    gc = cfg["grpo"]
    run = gc["smoke" if args.smoke else "full"]
    suffix = "_smoke" if args.smoke else ""
    device = pick_device()
    recs = read_jsonl(Path(cfg["synthetic"]["out_dir"] + suffix) / "test.jsonl")[: run["n_eval"]]
    golds = [r["staging"] for r in recs]
    report = {"n": len(recs), "smoke": args.smoke, "templates": sorted({r["template_id"] for r in recs}), "systems": {}}

    for name, ext in (("rules_train_only", False), ("rules_train_val", True)):
        preds = [predict_stage(r["report_staging"], extended=ext) for r in recs]
        report["systems"][name] = {"scores": score(preds, golds)}

    base_name = cfg["models"][run["model"]]
    sft_merged = Path(cfg["staging_sft"]["output_dir"] + suffix) / "merged"
    candidates = {  # name -> (base model, adapter or None)
        "base": (base_name, None),
        "grpo": (base_name, Path(gc["output_dir"]) / f"grpo{suffix}" / "adapter"),
        "sft": (str(sft_merged), None),
        "sft_grpo": (str(sft_merged), Path(gc["output_dir"]) / f"sft_grpo{suffix}" / "adapter"),
    }
    llm_systems = {}
    for name, (mname, ad) in candidates.items():
        needed = [p for p in ([Path(mname)] if name.startswith("sft") else []) + ([ad] if ad else []) if not p.exists()]
        if needed:
            print(f"{name}: missing {needed} -> not run")
            continue
        llm_systems[name] = (mname, str(ad) if ad else None)
    majority = Counter(r["staging"]["stage"] for r in read_jsonl(Path(cfg["synthetic"]["out_dir"] + suffix) / "train.jsonl")).most_common(1)[0][0]
    report["systems"]["majority_class"] = {"scores": {"stage_acc": round(sum(g_["stage"] == majority for g_ in golds) / len(golds), 4),
                                                      "predicts": majority}}
    for name, (mname, ad) in llm_systems.items():
        model, tok = load_causal_lm(mname, device, adapter=ad)
        t0 = time.time()
        outs = chat(model, tok, [build_messages(r["report_staging"]) for r in recs],
                    max_new_tokens=run["max_completion_length"] + 128, batch_size=16 if device == "cuda" else 2)
        preds = [parse_output(o) for o in outs]
        s = score(preds, golds)
        s["mean_reward"] = round(sum(staging_reward(o, gg)["total"] for o, gg in zip(outs, golds, strict=True)) / len(golds), 4)
        s["mean_output_chars"] = round(sum(len(o) for o in outs) / len(outs), 1)
        s["seconds"] = round(time.time() - t0, 1)
        errors = Counter((p["stage"], gg["stage"]) for p, gg in zip(preds, golds, strict=True) if p["stage"] != gg["stage"])
        report["systems"][name] = {"scores": s, "top_confusions": [[f"pred {a} / gold {b}", c] for (a, b), c in errors.most_common(8)],
                                   "examples": [{"case_id": r["case_id"], "output": o, "gold": gg}
                                                for r, o, gg in zip(recs[:4], outs[:4], golds[:4], strict=True)]}
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    for k, v in report["systems"].items():
        print(f"{k:18s}", v["scores"])
    out = Path(f"results/staging_eval{suffix}.json")
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print("saved", out)


if __name__ == "__main__":
    main()
