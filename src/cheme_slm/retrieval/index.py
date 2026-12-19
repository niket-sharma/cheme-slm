"""Lexical BM25 index over reference chunks (F6-01).

Terms are lowercase alphanumeric words with a light plural-stripping stemmer and English stop
words removed; the chunk title is indexed with its text. Postings are stored as CSR arrays
(``ptr``, ``doc``, ``tf``) in one ``.npz``; chunk metadata is a JSONL file in index order.

Files in an index directory: ``postings.npz``, ``chunks.jsonl``, ``manifest.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from cheme_slm.retrieval.ingest import Chunk

INDEX_VERSION = 1
POSTINGS_FILE = "postings.npz"
CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"

STOP_WORDS = frozenset(
    """a an and are as at be been but by can could do does did for from had has have how i if in
    into is it its may me might more most my no not of on or our shall should so some such than
    that the their them then there these they this those to too was we were what when where which
    who whom why will with would you your about also any each other only over own same very s t
    just both few further once here again explain describe briefly tell define definition mean
    meant please give""".split()
)
_WORD = re.compile(r"[a-z0-9]+")


def stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in _WORD.findall(text.lower()) if w not in STOP_WORDS]


class BM25Index:
    def __init__(
        self,
        chunks: list[Chunk],
        vocab: dict[str, int],
        ptr: np.ndarray,
        doc: np.ndarray,
        tf: np.ndarray,
        doc_len: np.ndarray,
        *,
        k1: float,
        b: float,
        manifest: dict[str, Any],
    ):
        self.chunks = chunks
        self.vocab = vocab
        self.ptr, self.doc, self.tf, self.doc_len = ptr, doc, tf, doc_len
        self.k1, self.b = k1, b
        self.avgdl = float(doc_len.mean()) if len(doc_len) else 0.0
        n = len(chunks)
        df = np.diff(ptr).astype(np.float64)
        self.idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5))  # BM25+ style, always >= 0
        self.manifest = manifest
        self._by_id = {c.chunk_id: i for i, c in enumerate(chunks)}

    def __len__(self) -> int:
        return len(self.chunks)

    def get(self, chunk_id: str) -> Chunk | None:
        i = self._by_id.get(chunk_id)
        return None if i is None else self.chunks[i]

    def scores(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        """BM25 score per chunk and IDF-weighted query coverage per chunk.

        Coverage is the share of the query's IDF mass whose terms the chunk contains (terms
        unknown to the index count against it), so filler words weigh little.
        """
        terms = list(dict.fromkeys(tokenize(query)))
        n = len(self.chunks)
        score = np.zeros(n, dtype=np.float64)
        covered = np.zeros(n, dtype=np.float64)
        unknown_idf = float(np.log(1.0 + (n + 0.5) / 0.5))
        total = 0.0
        norm = self.k1 * (1.0 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))
        for t in terms:
            j = self.vocab.get(t)
            if j is None:
                total += unknown_idf
                continue
            total += self.idf[j]
            lo, hi = self.ptr[j], self.ptr[j + 1]
            d = self.doc[lo:hi]
            f = self.tf[lo:hi].astype(np.float64)
            score[d] += self.idf[j] * f * (self.k1 + 1.0) / (f + norm[d])
            covered[d] += self.idf[j]
        return score, covered / total if total > 0 else covered

    def save(self, out: Path) -> Path:
        """Write atomically: build in ``out.tmp``, then replace ``out``."""
        tmp = out.with_name(out.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        np.savez(
            tmp / POSTINGS_FILE,
            ptr=self.ptr,
            doc=self.doc,
            tf=self.tf,
            doc_len=self.doc_len,
            terms=np.array(sorted(self.vocab, key=self.vocab.get), dtype=object),
        )
        with open(tmp / CHUNKS_FILE, "w", encoding="utf-8") as fh:
            for c in self.chunks:
                fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        (tmp / MANIFEST_FILE).write_text(json.dumps(self.manifest, indent=2) + "\n")
        if out.exists():
            shutil.rmtree(out)
        os.replace(tmp, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> BM25Index:
        root = Path(path)
        manifest = json.loads((root / MANIFEST_FILE).read_text())
        if manifest.get("index_version") != INDEX_VERSION:
            raise ValueError(f"{root}: index_version {manifest.get('index_version')!r}")
        chunks_path = root / CHUNKS_FILE
        if _sha256(chunks_path) != manifest["chunks_sha256"]:
            raise ValueError(f"{root}: chunks.jsonl does not match the manifest")
        with open(chunks_path, encoding="utf-8") as fh:
            chunks = [Chunk(**json.loads(line)) for line in fh]
        z = np.load(root / POSTINGS_FILE, allow_pickle=True)  # our own file: term strings
        vocab = {str(t): i for i, t in enumerate(z["terms"])}
        return cls(
            chunks,
            vocab,
            z["ptr"],
            z["doc"],
            z["tf"],
            z["doc_len"],
            k1=manifest["bm25"]["k1"],
            b=manifest["bm25"]["b"],
            manifest=manifest,
        )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _chunks_sha(chunks: Sequence[Chunk]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update((json.dumps(asdict(c), ensure_ascii=False) + "\n").encode("utf-8"))
    return h.hexdigest()


def build_index(
    chunks: list[Chunk],
    *,
    k1: float,
    b: float,
    title_weight: int = 1,
    sources: list[dict] | None = None,
) -> BM25Index:
    """`title_weight`: the title's terms are counted this many times (a title match ranks the
    article's own passages above passing mentions elsewhere)."""
    vocab: dict[str, int] = {}
    term_ids: list[np.ndarray] = []
    tfs: list[np.ndarray] = []
    docs: list[np.ndarray] = []
    doc_len = np.zeros(len(chunks), dtype=np.float32)
    for i, c in enumerate(chunks):
        toks = tokenize(c.title) * title_weight + tokenize(c.text)
        doc_len[i] = len(toks)
        cnt = Counter(toks)
        ids = np.fromiter((vocab.setdefault(t, len(vocab)) for t in cnt), np.int64, len(cnt))
        term_ids.append(ids)
        tfs.append(np.fromiter(cnt.values(), np.float32, len(cnt)))
        docs.append(np.full(len(cnt), i, dtype=np.int32))
    if chunks:
        t_all, f_all, d_all = np.concatenate(term_ids), np.concatenate(tfs), np.concatenate(docs)
    else:
        t_all = np.zeros(0, np.int64)
        f_all = np.zeros(0, np.float32)
        d_all = np.zeros(0, np.int32)
    order = np.argsort(t_all, kind="stable")  # stable: postings stay in chunk order
    counts = np.bincount(t_all, minlength=len(vocab))
    ptr = np.zeros(len(vocab) + 1, dtype=np.int64)
    np.cumsum(counts, out=ptr[1:])
    manifest = {
        "index_version": INDEX_VERSION,
        "chunks": len(chunks),
        "terms": len(vocab),
        "postings": int(len(t_all)),
        "chunks_sha256": None,  # filled below from the serialized form
        "bm25": {"k1": k1, "b": b, "title_weight": title_weight},
        "sources": sources or [],
    }
    index = BM25Index(
        chunks, vocab, ptr, d_all[order], f_all[order], doc_len, k1=k1, b=b, manifest=manifest
    )
    manifest["chunks_sha256"] = _chunks_sha(chunks)
    return index
