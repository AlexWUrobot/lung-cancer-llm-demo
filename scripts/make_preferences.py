"""Synthesise preference pairs for RLHF with a RULE-BASED rubric (not real clinician preferences).

For each question, sample candidates from the 0.5B policy under three system-prompt styles, score them with
src.rlhf.rubric.rubric_score, and pair high- vs low-scoring answers (margin >= min_margin). The stored prompt
always uses the neutral policy system prompt, so the reward model sees the same input format as PPO.
"""

import argparse
import json
from pathlib import Path

import yaml

from src.llm import chat, load_causal_lm, pick_device
from src.rlhf.prompts import build_prompts
from src.rlhf.rubric import rubric_components, rubric_score
from src.rlhf.styles import CANDIDATE_STYLES, policy_messages


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    rc = cfg["rlhf"]
    prompts = build_prompts(cfg["seed"])
    if args.smoke:
        prompts = {k: v[:3] for k, v in prompts.items()}
    model, tok = load_causal_lm(cfg["models"][rc["policy"]], pick_device())
    out_dir = Path(rc["data_dir"] + ("_smoke" if args.smoke else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    k = rc["candidates_per_style"]
    for split, items in prompts.items():
        convs, meta = [], []
        for it in items:
            for style, sys_prompt in CANDIDATE_STYLES.items():
                for _ in range(k):
                    convs.append([{"role": "system", "content": sys_prompt}, {"role": "user", "content": it["question"]}])
                    meta.append((it, style))
        outs = chat(model, tok, convs, max_new_tokens=64 if args.smoke else 300, temperature=0.9, batch_size=24)
        by_q: dict[str, list] = {}
        for (it, style), o in zip(meta, outs, strict=True):
            by_q.setdefault(it["question"], []).append({"style": style, "text": o, "score": rubric_score(o)})
        pairs = []
        for q, cands in by_q.items():
            cands.sort(key=lambda c: -c["score"])
            for i in range(len(cands) // 2):
                hi, lo = cands[i], cands[-1 - i]
                if hi["score"] - lo["score"] >= rc["min_margin"]:
                    pairs.append({"prompt": policy_messages(q),
                                  "chosen": [{"role": "assistant", "content": hi["text"]}],
                                  "rejected": [{"role": "assistant", "content": lo["text"]}],
                                  "margin": round(hi["score"] - lo["score"], 3),
                                  "chosen_style": hi["style"], "rejected_style": lo["style"],
                                  "source": "rule-synthesized (src/rlhf/rubric.py); NOT clinician preferences"})
        with (out_dir / f"{split}_prefs.jsonl").open("w") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        comps = [rubric_components(c["text"]) for cs in by_q.values() for c in cs]
        print(f"{split}: {len(items)} questions, {len(outs)} candidates -> {len(pairs)} pairs; "
              f"mean words {sum(c['words'] for c in comps) / len(comps):.0f}")


if __name__ == "__main__":
    main()
