"""Build a retrieval corpus from downloaded PubMed abstracts and ClinicalTrials.gov records.

One document = one abstract or one trial record, so every retrieved passage maps to exactly one
citable ID ("PMID:<n>" or "NCT<n>").
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Doc:
    doc_id: str  # "PMID:12345" or "NCT01234567"
    title: str
    text: str
    source: str  # "pubmed" | "ctgov"
    year: str = ""

    @property
    def full(self) -> str:
        return f"{self.title}\n{self.text}"


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def trial_text(t: dict) -> str:
    parts = [t.get("summary", "")]
    if t.get("conditions"):
        parts.append("Conditions: " + "; ".join(t["conditions"]))
    if t.get("interventions"):
        parts.append("Interventions: " + "; ".join(t["interventions"]))
    if t.get("phases"):
        parts.append("Phase: " + ", ".join(t["phases"]))
    if t.get("status"):
        parts.append(f"Status: {t['status']}")
    if t.get("enrollment"):
        parts.append(f"Enrollment: {t['enrollment']}")
    if t.get("primary_outcomes"):
        parts.append("Primary outcomes: " + "; ".join(t["primary_outcomes"]))
    return "\n".join(p for p in parts if p)


def load_corpus(raw_dir: str | Path = "data/raw", suffix: str = "") -> list[Doc]:
    raw = Path(raw_dir)
    docs = [Doc(f"PMID:{a['pmid']}", a["title"], a["abstract"], "pubmed", a.get("year", ""))
            for a in _read(raw / f"pubmed{suffix}.jsonl")]
    docs += [Doc(t["nct_id"], t["title"], trial_text(t), "ctgov", (t.get("start_date") or "")[:4])
             for t in _read(raw / f"trials{suffix}.jsonl")]
    if not docs:
        raise FileNotFoundError(f"No corpus files in {raw}; run `make data` first.")
    return docs
