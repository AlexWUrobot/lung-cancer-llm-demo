"""Retrieval-augmented answering with citations and two-stage abstention.

Stage 1 (retrieval gate): if the best cross-encoder relevance is below `abstain_threshold`, abstain
without calling the LLM. Stage 2 (LLM): the model is instructed to reply INSUFFICIENT_EVIDENCE when
the passages do not answer the question.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.llm import chat

ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"
ABSTAIN_MESSAGE = "I cannot answer this from the retrieved evidence (insufficient evidence)."
CITATION_RE = re.compile(r"PMID:\s?\d+|NCT\d{8}")

SYSTEM_PROMPT = (
    "You are a careful assistant that answers questions about lung cancer research literature and clinical "
    "trials. This is for research and education only, not medical advice.\n"
    "Rules:\n"
    "1. Use ONLY the evidence passages provided. Do not use outside knowledge.\n"
    "2. Cite every factual sentence with the passage ID in square brackets, e.g. [PMID:12345678] or [NCT01234567].\n"
    "3. Be concise (at most 5 sentences). State numbers exactly as written in the passages.\n"
    f"4. If the passages do not contain evidence that answers the question, reply with exactly: {ABSTAIN_TOKEN}\n"
    "Example of the required format (fictional IDs):\n"
    "Drug X improved median progression-free survival versus placebo (10.1 vs 5.2 months) [PMID:11111111]. "
    "Grade 3 or higher adverse events occurred in 30% of patients [PMID:11111111]. "
    "A phase 3 trial of drug X is ongoing [NCT00000000]."
)
REMINDER = (f"Answer in plain sentences. End every sentence with its source ID in square brackets. "
            f"If the passages do not answer the question, reply exactly {ABSTAIN_TOKEN}.")


@dataclass
class RagAnswer:
    question: str
    answer: str
    abstained: bool
    abstain_reason: str | None
    citations: list[str]
    context_ids: list[str]
    top_score: float
    passages: list[dict] = field(default_factory=list)


def normalize_citation(c: str) -> str:
    return c.replace(" ", "")


def extract_citations(text: str) -> list[str]:
    seen: list[str] = []
    for c in CITATION_RE.findall(text):
        c = normalize_citation(c)
        if c not in seen:
            seen.append(c)
    return seen


def build_messages(question: str, passages: list[dict], max_chars: int) -> list[dict]:
    ctx = "\n\n".join(f"[{p['doc_id']}] {p['title']}\n{p['text'][:max_chars]}" for p in passages)
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Evidence passages:\n{ctx}\n\nQuestion: {question}\n\n{REMINDER}"}]


class RagAnswerer:
    def __init__(self, pipeline, model, tok, cfg: dict):
        self.pipe, self.model, self.tok, self.cfg = pipeline, model, tok, cfg["rag"]

    def retrieve(self, question: str) -> list[dict]:
        hits = self.pipe.search(question, "hybrid_rerank", k=self.cfg["top_k"])
        return [{"doc_id": d, "score": s, "title": self.pipe.by_id[d].title, "text": self.pipe.by_id[d].text}
                for d, s in hits]

    def answer_many(self, questions: list[str], use_gate: bool = True) -> list[RagAnswer]:
        retrieved = [self.retrieve(q) for q in questions]
        results: list[RagAnswer | None] = [None] * len(questions)
        to_generate = []
        for i, (q, ps) in enumerate(zip(questions, retrieved, strict=True)):
            top = ps[0]["score"] if ps else 0.0
            if use_gate and top < self.cfg["abstain_threshold"]:
                results[i] = RagAnswer(q, ABSTAIN_MESSAGE, True, "retrieval_gate", [], [p["doc_id"] for p in ps], top, ps)
            else:
                to_generate.append(i)
        msgs = [build_messages(questions[i], retrieved[i], self.cfg["max_passage_chars"]) for i in to_generate]
        outs = chat(self.model, self.tok, msgs, max_new_tokens=self.cfg["max_new_tokens"]) if msgs else []
        for i, out in zip(to_generate, outs, strict=True):
            ps = retrieved[i]
            llm_abstain = ABSTAIN_TOKEN in out
            results[i] = RagAnswer(questions[i], ABSTAIN_MESSAGE if llm_abstain else out, llm_abstain,
                                   "llm" if llm_abstain else None, [] if llm_abstain else extract_citations(out),
                                   [p["doc_id"] for p in ps], ps[0]["score"] if ps else 0.0, ps)
        return results  # type: ignore[return-value]
