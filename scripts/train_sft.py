"""LoRA / QLoRA SFT for task 2 (report -> JSON), using TRL SFTTrainer (trl==1.12.0).

  python -m scripts.train_sft --method lora  --smoke   # 0.5B, 4 steps, CPU OK
  python -m scripts.train_sft --method qlora --full    # 1.5B in 4-bit NF4 (needs CUDA)

Same data, same hyper-parameters and same LoRA config for both methods; only the base-model precision
differs (bf16 vs 4-bit NF4). Peak VRAM and wall time are written to <output_dir>/train_stats.json.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from datasets import Dataset

from src.data.synth import read_jsonl
from src.sft.extraction import to_sft_example


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["lora", "qlora"], required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    sc = cfg["sft"]
    run = sc["smoke" if args.smoke else "full"]
    cuda = torch.cuda.is_available()
    if args.method == "qlora" and not cuda:
        print("QLoRA needs CUDA (bitsandbytes 4-bit kernels). No CUDA device found -> skipping QLoRA.")
        return

    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    model_name = cfg["models"][run["model"]]
    data_dir = Path(cfg["synthetic"]["out_dir"] + ("_smoke" if args.smoke else ""))
    train = [to_sft_example(r) for r in read_jsonl(data_dir / "train.jsonl")[: run["n_train"]]]
    val = [to_sft_example(r) for r in read_jsonl(data_dir / "val.jsonl")[: run["n_eval"]]]
    out_dir = Path(sc["output_dir"]) / f"{args.method}{'_smoke' if args.smoke else ''}"

    lc = sc["lora"]
    peft_config = LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                             target_modules=lc["target_modules"], task_type="CAUSAL_LM")
    quant = None
    if args.method == "qlora":
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16)
    targs = SFTConfig(
        output_dir=str(out_dir),
        max_length=sc["max_length"],
        per_device_train_batch_size=run["per_device_batch"],
        per_device_eval_batch_size=run["per_device_batch"],
        gradient_accumulation_steps=run["grad_accum"],
        learning_rate=run["lr"],
        num_train_epochs=run.get("epochs", 1),
        max_steps=run.get("max_steps", -1),
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # transformers 5: a float in (0, 1) is a ratio of total steps
        logging_steps=1 if args.smoke else 10,
        eval_strategy="no" if args.smoke else "steps",
        eval_steps=100,
        save_strategy="no",
        bf16=cuda,
        gradient_checkpointing=sc["gradient_checkpointing"] and cuda,
        model_init_kwargs={"dtype": torch.bfloat16 if cuda else torch.float32},
        report_to="none",
        seed=cfg["seed"],
        use_cpu=not cuda,
    )
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer = SFTTrainer(model=model_name, args=targs, train_dataset=Dataset.from_list(train),
                         eval_dataset=Dataset.from_list(val), peft_config=peft_config, quantization_config=quant)
    load_s = time.time() - t0
    t1 = time.time()
    result = trainer.train()
    train_s = time.time() - t1
    eval_metrics = trainer.evaluate() if not args.smoke else {}
    trainer.save_model(str(out_dir / "adapter"))
    n_trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    stats = {
        "method": args.method, "model": model_name, "smoke": args.smoke, "device": "cuda" if cuda else "cpu",
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "n_train": len(train), "steps": result.global_step, "train_loss": round(result.training_loss, 4),
        "eval_loss": round(eval_metrics.get("eval_loss", float("nan")), 4) if eval_metrics else None,
        "train_seconds": round(train_s, 1), "load_seconds": round(load_s, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2) if cuda else None,
        "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 2) if cuda else None,
        "trainable_params": n_trainable, "lora": lc, "quantization": "nf4-double-quant" if quant else "bf16",
        "gradient_checkpointing": targs.gradient_checkpointing,
    }
    (out_dir / "train_stats.json").write_text(json.dumps(stats, indent=1))
    Path("results").mkdir(exist_ok=True)
    Path(f"results/sft_train_{args.method}{'_smoke' if args.smoke else ''}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
