"""SFT 'cold start' for task 3: teach the output format with program-generated reasoning traces, then merge.

The merged model is the starting point for SFT+GRPO (python -m scripts.train_grpo --init-model ...).
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from datasets import Dataset

from src.data.synth import read_jsonl
from src.rlvr.staging_task import build_messages


def target(r: dict) -> str:
    g = r["staging"]
    return f"<reasoning>\n{r['staging_reasoning']}\n</reasoning>\nT: {g['T']}\nN: {g['N']}\nM: {g['M']}\nStage: {g['stage']}"


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    sc = cfg["staging_sft"]
    run = sc["smoke" if args.smoke else "full"]
    suffix = "_smoke" if args.smoke else ""
    cuda = torch.cuda.is_available()
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    recs = read_jsonl(Path(cfg["synthetic"]["out_dir"] + suffix) / "train.jsonl")[: run["n_train"]]
    ds = Dataset.from_list([{"prompt": build_messages(r["report_staging"]),
                             "completion": [{"role": "assistant", "content": target(r)}]} for r in recs])
    model_name = cfg["models"][run["model"]]
    out_dir = Path(sc["output_dir"] + suffix)
    targs = SFTConfig(output_dir=str(out_dir / "ckpt"), max_length=1536, per_device_train_batch_size=run["per_device_batch"],
                      gradient_accumulation_steps=run["grad_accum"], learning_rate=run["lr"], num_train_epochs=1,
                      max_steps=run.get("max_steps", -1), lr_scheduler_type="cosine", warmup_steps=0.03,
                      logging_steps=10, save_strategy="no", bf16=cuda, gradient_checkpointing=cuda,
                      model_init_kwargs={"dtype": torch.bfloat16 if cuda else torch.float32}, report_to="none",
                      seed=cfg["seed"], use_cpu=not cuda)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model_name, args=targs, train_dataset=ds, peft_config=lora)
    t0 = time.time()
    res = trainer.train()
    secs = time.time() - t0
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(str(out_dir / "merged"))
    trainer.processing_class.save_pretrained(str(out_dir / "merged"))
    stats = {"model": model_name, "n_train": len(recs), "steps": res.global_step, "train_loss": round(res.training_loss, 4),
             "train_seconds": round(secs, 1), "merged_path": str(out_dir / "merged")}
    Path(f"results/staging_sft_train{suffix}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
