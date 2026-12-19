"""Search the reference index (F6-01). Returns `RetrievedPassage`s (plan v1.1 §6.4).

A passage is returned only if its BM25 score reaches ``min_score`` and it contains at least
``min_query_coverage`` of the query's IDF mass (`BM25Index.scores`); otherwise the query has
no evidence and grounded mode says so instead of answering. Passages with identical text are
returned once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cheme_slm.config import RetrievalConfig
from cheme_slm.retrieval.index import BM25Index


@dataclass(frozen=True)
class RetrievedPassage:
    chunk_id: str
    source_id: str
    source_hash: str
    text: str
    location: str
    retrieval_score: float
    title: str = ""
    license: str = ""


class Retriever:
    def __init__(
        self, index: BM25Index, *, top_k: int, min_score: float, min_query_coverage: float
    ):
        self.index = index
        self.top_k = top_k
        self.min_score = min_score
        self.min_query_coverage = min_query_coverage

    @classmethod
    def from_config(cls, cfg: RetrievalConfig) -> Retriever:
        return cls(
            BM25Index.load(Path(cfg.index_dir)),
            top_k=cfg.top_k,
            min_score=cfg.min_score,
            min_query_coverage=cfg.min_query_coverage,
        )

    @property
    def version(self) -> str:
        return str(self.index.manifest.get("chunks_sha256", ""))[:12]

    def search(self, query: str, k: int | None = None) -> list[RetrievedPassage]:
        k = self.top_k if k is None else k
        if k <= 0 or len(self.index) == 0:
            return []
        score, coverage = self.index.scores(query)
        ok = (score >= self.min_score) & (coverage >= self.min_query_coverage - 1e-12)
        ok &= score > 0
        cand = np.flatnonzero(ok)
        if cand.size == 0:
            return []
        # highest score first; ties broken by index order so results are deterministic
        order = cand[np.lexsort((cand, -score[cand]))]
        out: list[RetrievedPassage] = []
        seen: set[str] = set()
        for i in order:
            c = self.index.chunks[int(i)]
            if c.text in seen:
                continue
            seen.add(c.text)
            out.append(
                RetrievedPassage(
                    chunk_id=c.chunk_id,
                    source_id=c.source_id,
                    source_hash=c.source_hash,
                    text=c.text,
                    location=c.location,
                    retrieval_score=float(score[i]),
                    title=c.title,
                    license=c.license,
                )
            )
            if len(out) == k:
                break
        return out
