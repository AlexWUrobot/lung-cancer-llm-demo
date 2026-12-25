# lung-cancer-llm-demo

> **Research/education only, not medical advice.** All cases and reports are **synthetic**. No real patient data.

One lung-cancer scenario, end to end, showing the differences and combinations of **RAG**, **SFT (LoRA / QLoRA)**, and **RL (RLHF + PPO, RLVR + GRPO)**.

**Status: work in progress (scaffold only).** Results will be added only from actual saved runs; anything not run is marked "not run".

Planned tasks:
1. RAG Q&A over PubMed abstracts and ClinicalTrials.gov records, with PMID/NCT citations and abstention.
2. Structured extraction from synthetic pathology/CT reports into JSON.
3. TNM staging reasoning (simplified AJCC 8th edition demo; note that a 9th edition exists).
