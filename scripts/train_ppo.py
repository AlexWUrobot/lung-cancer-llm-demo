"""RLHF with PPO (trl.experimental.ppo, trl==1.12.0 - the last TRL release that ships PPOTrainer).

Feedback source = RLHF: a reward model trained on (rule-synthesised) preference pairs.
Algorithm = PPO: clipped policy-gradient updates with a learned value model (critic) and a KL penalty to the
reference policy. Policy uses LoRA, so the reference model is the same network with the adapter disabled.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from datasets import Dataset

from src.rlhf.prompts import build_prompts
from src.rlhf.styles import policy_messages


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    rc = cfg["rlhf"]
    run = rc["ppo_smoke" if args.smoke else "ppo_full"]
    suffix = "_smoke" if args.smoke else ""
    cuda = torch.cuda.is_available()

    from peft import LoraConfig
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
    )
    from trl.experimental.ppo import PPOConfig, PPOTrainer

    policy_name = cfg["models"][rc["policy"]]
    rm_path = str(Path(rc["output_dir"] + suffix) / "reward_model")
    tok = AutoTokenizer.from_pretrained(policy_name, padding_side="left")
    dtype = torch.bfloat16 if cuda else torch.float32
    policy = AutoModelForCausalLM.from_pretrained(policy_name, dtype=dtype)
    reward_model = AutoModelForSequenceClassification.from_pretrained(rm_path, num_labels=1, dtype=dtype)
    value_model = AutoModelForSequenceClassification.from_pretrained(rm_path, num_labels=1, dtype=dtype)  # critic init from RM
    for m in (reward_model, value_model):
        m.config.pad_token_id = tok.pad_token_id

    qs = [p["question"] for p in build_prompts(cfg["seed"])["train"]]
    def encode(q):
        return {"input_ids": tok.apply_chat_template(policy_messages(q), add_generation_prompt=True, tokenize=True,
                                                    return_dict=False)}
    # repeat prompts so that the dataloader never runs dry for the configured number of episodes
    reps = max(1, run["total_episodes"] // len(qs) + 1)
    train_ds = Dataset.from_list([encode(q) for q in qs] * reps)
    eval_ds = Dataset.from_list([encode(q) for q in qs[:8]])

    out_dir = Path(rc["output_dir"] + suffix) / "ppo"
    targs = PPOConfig(
        output_dir=str(out_dir), total_episodes=run["total_episodes"], per_device_train_batch_size=run["per_device_batch"],
        gradient_accumulation_steps=run["grad_accum"], num_ppo_epochs=run["num_ppo_epochs"],
        num_mini_batches=run["num_mini_batches"], response_length=run["response_length"], learning_rate=run["lr"],
        kl_coef=run["kl_coef"], temperature=run["temperature"], missing_eos_penalty=run["missing_eos_penalty"],
        stop_token="eos", local_rollout_forward_batch_size=run["per_device_batch"], num_sample_generations=0,
        bf16=cuda, report_to="none", save_strategy="no", logging_steps=1, seed=cfg["seed"], use_cpu=not cuda,
        gradient_checkpointing=cuda,
    )
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = PPOTrainer(args=targs, processing_class=tok, model=policy, ref_model=None, reward_model=reward_model,
                         value_model=value_model, train_dataset=train_ds, eval_dataset=eval_ds,
                         data_collator=DataCollatorWithPadding(tok), peft_config=lora)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    secs = time.time() - t0
    trainer.policy_model.save_pretrained(str(out_dir / "adapter"))
    keys = ("episode", "objective/scores", "objective/kl", "objective/rlhf_reward", "objective/entropy",
            "policy/approxkl_avg", "policy/clipfrac_avg", "val/num_eos_tokens", "loss/value_avg")
    hist = [{k: h[k] for k in keys if k in h} for h in trainer.state.log_history if "objective/scores" in h]
    stats = {"policy": policy_name, "reward_model": rm_path, "smoke": args.smoke, "train_seconds": round(secs, 1),
             "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2) if cuda else None,
             "config": run, "log": hist}
    Path(f"results/ppo_train{suffix}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "log"}, indent=1))
    if hist:
        print("RM score first/last log:", hist[0].get("objective/scores"), hist[-1].get("objective/scores"))


if __name__ == "__main__":
    main()
