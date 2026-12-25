"""BM25, dense (embedding + FAISS), hybrid (RRF) and cross-encoder reranking."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from src.rag.corpus import Doc

_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
_STOP = set("a an and are as at be by for from has have in is it its of on or that the this to was were what which with "
            "who whom does do did how than vs versus".split())


def tokenize(text: str) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    out = []
    for t in toks:
        if t in _STOP:
            continue
        out.append(t)
        if "-" in t:  # index "pd-l1" also as "pd", "l1" and "pdl1"
            parts = t.split("-")
            out.extend(parts)
            out.append("".join(parts))
    return out


class BM25Retriever:
    def __init__(self, docs: list[Doc]):
        from rank_bm25 import BM25Okapi

        self.docs = docs
        self.bm25 = BM25Okapi([tokenize(d.full) for d in docs])

    def search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        idx = np.argsort(-scores)[:k]
        return [(self.docs[i].doc_id, float(scores[i])) for i in idx]


class DenseRetriever:
    # bge-*-en-v1.5 recommends this instruction for short queries (model card).
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, docs: list[Doc], model_name: str, device: str | None = None,
                 index_dir: str | Path | None = None, batch_size: int = 64):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.docs = docs
        self.model = SentenceTransformer(model_name, device=device)
        ids = [d.doc_id for d in docs]
        cache = Path(index_dir) if index_dir else None
        if cache and (cache / "dense.faiss").exists() and json.loads((cache / "dense_ids.json").read_text()) == ids:
            self.index = faiss.read_index(str(cache / "dense.faiss"))
        else:
            emb = self.model.encode([d.full for d in docs], batch_size=batch_size, normalize_embeddings=True,
                                    show_progress_bar=False, convert_to_numpy=True).astype("float32")
            self.index = faiss.IndexFlatIP(emb.shape[1])  # cosine similarity on normalized vectors
            self.index.add(emb)
            if cache:
                cache.mkdir(parents=True, exist_ok=True)
                faiss.write_index(self.index, str(cache / "dense.faiss"))
                (cache / "dense_ids.json").write_text(json.dumps(ids))

    def search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        q = self.model.encode([self.QUERY_PREFIX + query], normalize_embeddings=True, convert_to_numpy=True)
        scores, idx = self.index.search(q.astype("float32"), k)
        return [(self.docs[i].doc_id, float(s)) for i, s in zip(idx[0], scores[0], strict=True) if i >= 0]


def rrf_fuse(rankings: list[list[tuple[str, float]]], k: int = 60, top: int = 50) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion (Cormack et al., SIGIR 2009): score(d) = sum_r 1 / (k + rank_r(d))."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])[:top]


class HybridRetriever:
    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, rrf_k: int = 60):
        self.bm25, self.dense, self.rrf_k = bm25, dense, rrf_k

    def search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        return rrf_fuse([self.bm25.search(query, k), self.dense.search(query, k)], k=self.rrf_k, top=k)


class Reranker:
    def __init__(self, docs: list[Doc], model_name: str, device: str | None = None, max_length: int = 512):
        from sentence_transformers import CrossEncoder

        self.by_id = {d.doc_id: d for d in docs}
        self.model = CrossEncoder(model_name, device=device, max_length=max_length)

    def rerank(self, query: str, candidates: list[tuple[str, float]], top: int = 5) -> list[tuple[str, float]]:
        if not candidates:
            return []
        pairs = [(query, self.by_id[c].full) for c, _ in candidates]
        # bge-reranker outputs one relevance logit; sigmoid maps it to (0, 1) for thresholding.
        scores = self.model.predict(pairs, batch_size=32, show_progress_bar=False, activation_fn=_sigmoid)
        order = np.argsort(-np.asarray(scores))[:top]
        return [(candidates[i][0], float(scores[i])) for i in order]


def _sigmoid(x):
    import torch

    return torch.sigmoid(x)


class RetrievalPipeline:
    """Convenience wrapper exposing the four retrieval settings compared in the eval."""

    def __init__(self, docs: list[Doc], cfg: dict, device: str | None = None, index_dir: str | None = "data/index"):
        self.docs = docs
        self.by_id = {d.doc_id: d for d in docs}
        self.bm25 = BM25Retriever(docs)
        self.dense = DenseRetriever(docs, cfg["models"]["embedding"], device=device, index_dir=index_dir)
        self.hybrid = HybridRetriever(self.bm25, self.dense, rrf_k=cfg["rag"]["rrf_k"])
        self.reranker = Reranker(docs, cfg["models"]["reranker"], device=device)
        self.cfg = cfg["rag"]

    def search(self, query: str, method: str = "hybrid_rerank", k: int = 5) -> list[tuple[str, float]]:
        n = self.cfg["candidates"]
        if method == "bm25":
            return self.bm25.search(query, k)
        if method == "dense":
            return self.dense.search(query, k)
        if method == "hybrid":
            return self.hybrid.search(query, n)[:k]
        if method == "hybrid_rerank":
            return self.reranker.rerank(query, self.hybrid.search(query, n), top=k)
        raise ValueError(method)
