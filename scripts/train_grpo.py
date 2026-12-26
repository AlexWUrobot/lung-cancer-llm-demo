"""RLVR with GRPO for task 3 (report -> reasoning + stage), using trl.GRPOTrainer (trl==1.12.0).

Feedback source = RLVR: a program (src.rlvr.staging_task.staging_reward) checks the answer against the
AJCC table applied to the synthetic case's latent facts. Algorithm = GRPO: no value model; advantages are
rewards normalised within each group of `num_generations` samples for the same prompt.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from datasets import Dataset

from src.data.synth import read_jsonl
from src.rlvr.staging_task import build_messages, make_trl_reward_func


def to_example(r: dict) -> dict:
    g = r["staging"]
    return {"prompt": build_messages(r["report_staging"]), "gold_T": g["T"], "gold_N": g["N"], "gold_M": g["M"],
            "gold_stage": g["stage"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--init-model", default=None, help="start from this (e.g. SFT-merged) model instead of the base")
    ap.add_argument("--tag", default="grpo", help="output name: outputs/grpo/<tag>, results/<tag>_train.json")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    gc = cfg["grpo"]
    run = gc["smoke" if args.smoke else "full"]
    cuda = torch.cuda.is_available()

    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    suffix = "_smoke" if args.smoke else ""
    data_dir = Path(cfg["synthetic"]["out_dir"] + suffix)
    train = Dataset.from_list([to_example(r) for r in read_jsonl(data_dir / "train.jsonl")[: run["n_train"]]])
    out_dir = Path(gc["output_dir"]) / f"{args.tag}{suffix}"
    model_name = args.init_model or cfg["models"][run["model"]]
    lc = gc["lora"]
    targs = GRPOConfig(
        output_dir=str(out_dir),
        max_steps=args.max_steps or run["max_steps"],
        per_device_train_batch_size=run["per_device_batch"],
        gradient_accumulation_steps=run["grad_accum"],
        num_generations=run["num_generations"],
        max_completion_length=run["max_completion_length"],
        temperature=run["temperature"],
        learning_rate=run["lr"],
        beta=run["beta"],
        loss_type=gc["loss_type"],
        logging_steps=1,
        save_strategy="no",
        bf16=cuda,
        gradient_checkpointing=cuda,
        model_init_kwargs={"dtype": torch.bfloat16 if cuda else torch.float32},
        report_to="none",
        seed=cfg["seed"],
        use_cpu=not cuda,
    )
    peft_config = LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                             target_modules=lc["target_modules"], task_type="CAUSAL_LM")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    trainer = GRPOTrainer(model=model_name, reward_funcs=[make_trl_reward_func()], args=targs,
                          train_dataset=train, peft_config=peft_config)
    t0 = time.time()
    trainer.train()
    secs = time.time() - t0
    trainer.save_model(str(out_dir / "adapter"))
    hist = [{k: v for k, v in h.items() if k in ("step", "reward", "reward_std", "kl", "loss", "completions/mean_length",
                                                   "completions/clipped_ratio", "entropy")}
            for h in trainer.state.log_history if "reward" in h]
    stats = {"model": model_name, "smoke": args.smoke, "steps": trainer.state.global_step,
             "train_seconds": round(secs, 1), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2) if cuda else None,
             "config": {k: v for k, v in run.items()}, "loss_type": gc["loss_type"], "lora": lc, "log": hist}
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{args.tag}_train{suffix}.json").write_text(json.dumps(stats, indent=1))
    first, last = hist[:5], hist[-5:]
    avg = lambda xs: round(sum(x["reward"] for x in xs) / max(1, len(xs)), 3)  # noqa: E731
    print(json.dumps({k: v for k, v in stats.items() if k != "log"}, indent=1))
    print("mean reward first 5 logs:", avg(first), " last 5 logs:", avg(last))


if __name__ == "__main__":
    main()
