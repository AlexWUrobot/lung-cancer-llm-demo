"""RAG answer metrics: citation validity/correctness, NLI-based faithfulness, abstention accuracy."""

from __future__ import annotations

import re

import numpy as np

from src.rag.generate import CITATION_RE

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if len(s.strip()) > 3]


def strip_citations(s: str) -> str:
    s = CITATION_RE.sub("", s)
    return re.sub(r"\[\s*[,;\s]*\]", "", s).strip()


def citation_validity(citations: list[str], context_ids: list[str]) -> float | None:
    """Fraction of cited IDs that were actually in the provided context (1.0 = no invented IDs)."""
    if not citations:
        return None
    return sum(c in context_ids for c in citations) / len(citations)


def citation_precision(citations: list[str], gold: set[str]) -> float | None:
    """Fraction of cited IDs that are gold-relevant for the question."""
    if not citations:
        return None
    return sum(c in gold for c in citations) / len(citations)


class NLIFaithfulness:
    """Sentence-level faithfulness proxy with an NLI cross-encoder.

    A sentence counts as supported if P(entailment) >= threshold for at least one premise window. Premises are
    the passages it cites, or all retrieved passages when the sentence has no citation. Each passage is split
    into windows of `window` sentences (SummaC-style, Laban et al. 2022) because NLI models are trained on short
    premises. This is an automatic proxy, not a human judgement.
    """

    def __init__(self, model_name: str, device: str | None = None, threshold: float = 0.5, window: int = 3):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device, max_length=512)
        labels = {v.lower(): int(k) for k, v in self.model.model.config.id2label.items()}
        self.entail_idx = labels["entailment"]
        self.threshold = threshold
        self.window = window

    def _windows(self, passage: str) -> list[str]:
        sents = split_sentences(passage) or [passage]
        step = max(1, self.window - 1)
        return [" ".join(sents[i : i + self.window]) for i in range(0, max(1, len(sents) - 1), step)]

    def score(self, answer: str, passages: dict[str, str]) -> dict:
        sents = split_sentences(answer)
        supported = []
        for s in sents:
            cited = [c for c in (x.replace(" ", "") for x in CITATION_RE.findall(s)) if c in passages]
            premises = [passages[c] for c in cited] or list(passages.values())
            hyp = strip_citations(s)
            if not hyp or not premises:
                supported.append(False)
                continue
            pairs = [(w, hyp) for p in premises for w in self._windows(p)]
            probs = self.model.predict(pairs, apply_softmax=True, show_progress_bar=False, batch_size=64)
            supported.append(bool(np.max(np.asarray(probs)[:, self.entail_idx]) >= self.threshold))
        return {"n_sentences": len(sents), "n_supported": int(sum(supported)),
                "faithfulness": (sum(supported) / len(sents)) if sents else None}
