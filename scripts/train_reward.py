"""Train the RLHF reward model (Bradley-Terry) with trl.RewardTrainer and measure held-out preference accuracy."""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from datasets import Dataset

from src.data.synth import read_jsonl


@torch.no_grad()
def score_texts(model, tok, convs: list[list[dict]], device: str, batch: int = 8) -> list[float]:
    model.eval()
    tok.padding_side = "right"
    out = []
    for i in range(0, len(convs), batch):
        texts = [tok.apply_chat_template(c, tokenize=False) for c in convs[i : i + batch]]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        out += model(**enc).logits[:, 0].float().tolist()
    return out


def length_baselines(pairs: list[dict]) -> dict:
    """Accuracy of trivial 'reward models' that only look at length (ties count as wrong)."""
    n = max(1, len(pairs))
    lens = [(len(p["chosen"][0]["content"]), len(p["rejected"][0]["content"])) for p in pairs]
    return {"length_baseline_chosen_is_longer": round(sum(c > r for c, r in lens) / n, 4),
            "length_baseline_chosen_is_shorter": round(sum(c < r for c, r in lens) / n, 4)}


def pref_accuracy(model, tok, pairs: list[dict], device: str) -> dict:
    ch = score_texts(model, tok, [p["prompt"] + p["chosen"] for p in pairs], device)
    rj = score_texts(model, tok, [p["prompt"] + p["rejected"] for p in pairs], device)
    acc = sum(c > r for c, r in zip(ch, rj, strict=True)) / max(1, len(pairs))
    return {"n_pairs": len(pairs), "rm_accuracy": round(acc, 4), **length_baselines(pairs),
            "mean_margin": round(sum(c - r for c, r in zip(ch, rj, strict=True)) / max(1, len(pairs)), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--baselines-only", action="store_true",
                    help="only (re)compute the length baselines into the existing results file; no training")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    rc = cfg["rlhf"]
    suffix = "_smoke" if args.smoke else ""
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    data_dir = Path(rc["data_dir"] + suffix)
    train, held = read_jsonl(data_dir / "train_prefs.jsonl"), read_jsonl(data_dir / "heldout_prefs.jsonl")
    keep = ("prompt", "chosen", "rejected")
    if args.baselines_only:
        res_path = Path(f"results/reward_model{suffix}.json")
        res = json.loads(res_path.read_text())
        for key, pairs in [("heldout_before_training", held), ("heldout_after_training", held),
                           ("train_after_training", train)]:
            res[key].update(length_baselines(pairs))
        res_path.write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from trl import RewardConfig, RewardTrainer

    name = cfg["models"][rc["reward_backbone"]]
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1, dtype=torch.float32)
    model.config.pad_token_id = tok.pad_token_id
    out_dir = Path(rc["output_dir"] + suffix) / "reward_model"
    before = pref_accuracy(model.to(device), tok, held, device)
    targs = RewardConfig(output_dir=str(out_dir) + "_ckpt", num_train_epochs=rc["rm"]["epochs"] if not args.smoke else 1,
                         max_steps=2 if args.smoke else -1, per_device_train_batch_size=rc["rm"]["per_device_batch"],
                         learning_rate=rc["rm"]["lr"], max_length=rc["rm"]["max_length"], logging_steps=5,
                         save_strategy="no", report_to="none", bf16=cuda, gradient_checkpointing=cuda,
                         seed=cfg["seed"], use_cpu=not cuda)
    trainer = RewardTrainer(model=model, args=targs, processing_class=tok,
                            train_dataset=Dataset.from_list([{k: p[k] for k in keep} for p in train]))
    t0 = time.time()
    trainer.train()
    secs = time.time() - t0
    trainer.model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    after = pref_accuracy(trainer.model, tok, held, device)
    train_acc = pref_accuracy(trainer.model, tok, train, device)
    stats = {"backbone": name, "smoke": args.smoke, "n_train_pairs": len(train), "train_seconds": round(secs, 1),
             "heldout_before_training": before, "heldout_after_training": after, "train_after_training": train_acc,
             "note": "Preferences are rule-synthesized, not clinician judgements."}
    Path("results").mkdir(exist_ok=True)
    Path(f"results/reward_model{suffix}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
