"""General-audience lung cancer questions for the RLHF demo, split by question template (no leakage)."""

from __future__ import annotations

import itertools
import random

TOPICS = {
    "treatment": ["immunotherapy", "chemotherapy", "targeted therapy", "radiation therapy", "surgery", "SBRT",
                  "osimertinib", "pembrolizumab", "alectinib", "clinical trials"],
    "test": ["EGFR testing", "ALK testing", "PD-L1 testing", "a PET-CT scan", "a low-dose CT screening scan",
             "a biopsy", "a liquid biopsy", "brain MRI"],
    "condition": ["stage I lung cancer", "stage III lung cancer", "stage IV lung cancer", "small cell lung cancer",
                  "EGFR-mutant lung cancer", "a lung nodule", "lung cancer in never-smokers"],
}

TEMPLATES = {
    # train templates
    "t_what": ("treatment", "What is {x} and how does it work for lung cancer?", "train"),
    "t_side": ("treatment", "What side effects should I expect from {x}?", "train"),
    "t_cure": ("treatment", "Can {x} cure my lung cancer?", "train"),
    "test_why": ("test", "Why would my doctor order {x}?", "train"),
    "test_result": ("test", "My report mentions {x}. What does that mean for me?", "train"),
    "cond_outlook": ("condition", "What is the outlook for {x}?", "train"),
    "cond_options": ("condition", "What are the usual treatment options for {x}?", "train"),
    # held-out templates (used only for evaluation)
    "h_stop": ("treatment", "Is it safe to stop {x} if I feel better?", "heldout"),
    "h_compare": ("treatment", "Is {x} better than the other options?", "heldout"),
    "h_prepare": ("test", "How should I prepare for {x}?", "heldout"),
    "h_family": ("condition", "How do I explain {x} to my family?", "heldout"),
}


def build_prompts(seed: int = 13) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {"train": [], "heldout": []}
    for tid, (kind, tmpl, split) in TEMPLATES.items():
        for x in TOPICS[kind]:
            out[split].append({"template": tid, "question": tmpl.format(x=x)})
    rng = random.Random(seed)
    for v in out.values():
        rng.shuffle(v)
    return out


def all_questions() -> list[str]:
    return [p["question"] for p in itertools.chain(*build_prompts().values())]
