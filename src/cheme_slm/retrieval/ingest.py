"""Reference ingestion and chunking (F6-01).

``uv run python -m cheme_slm.retrieval.ingest --config configs/application.yaml`` reads the
permitted reference sources, chunks them and builds the BM25 index in ``retrieval.index_dir``.

Chunks are whole paragraphs packed up to ``chunk_words`` words; a longer paragraph is split at
sentence boundaries, and only a single over-long sentence is split mid-sentence. Lines that look
like equations or table rows are never separated from their paragraph. Back matter ("See also",
"References", ...) is dropped.

Every chunk records the source id, a SHA-256 of the document text, a title and a location, and
gets an immutable id ``{source}:{key[:12]}:{n}`` where ``key`` hashes the document id and text:
the same document always produces the same ids, a changed document produces new ones, and two
documents with identical text still get distinct ids.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from cheme_slm.config import RetrievalConfig, RetrievalSource, load_application_config

BACK_MATTER = {
    "see also",
    "references",
    "external links",
    "further reading",
    "notes",
    "bibliography",
    "sources",
    "citations",
    "footnotes",
}
_SENT = re.compile(r"(?<=[a-z0-9\)\]%][.!?])\s+(?=[A-Z(])")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class Document:
    source_id: str
    doc_id: str
    title: str
    text: str
    license: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source_id: str  # "{source}:{doc_id}"
    source_hash: str  # SHA-256 of the full document text
    title: str
    text: str
    location: str
    license: str


def doc_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_key(doc: Document) -> str:
    return hashlib.sha256(f"{doc.doc_id}\n{doc.text}".encode()).hexdigest()


def paragraphs(text: str) -> list[str]:
    """Non-empty paragraphs with whitespace normalized, back matter removed.

    A heading is a short line without final punctuation; reaching a back-matter heading ends
    the document. Headings themselves are kept out of the chunk text.
    """
    out: list[str] = []
    for raw in _CTRL.sub("", text).replace("\r", "").split("\n"):
        line = re.sub(r"[ \t]+", " ", raw).strip()
        if not line:
            continue
        is_heading = len(line) < 60 and not re.search(r"[.!?:;,]$", line) and len(line.split()) < 8
        if is_heading:
            if line.lower().strip("# ") in BACK_MATTER:
                break
            if not re.search(r"[=<>+]|\d", line):  # an equation or table line is content
                continue
        out.append(line)
    return out


def _split_long(par: str, max_words: int) -> list[str]:
    pieces: list[str] = []
    cur: list[str] = []
    for sent in _SENT.split(par):
        words = sent.split()
        while len(words) > max_words:  # a single very long sentence
            if cur:
                pieces.append(" ".join(cur))
                cur = []
            pieces.append(" ".join(words[:max_words]))
            words = words[max_words:]
        if cur and len(cur) + len(words) > max_words:
            pieces.append(" ".join(cur))
            cur = []
        cur.extend(words)
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def chunk_document(doc: Document, chunk_words: int) -> list[Chunk]:
    h = doc_hash(doc.text)
    key = chunk_key(doc)
    units: list[tuple[int, str]] = []  # (paragraph index, text)
    for i, par in enumerate(paragraphs(doc.text)):
        if len(par.split()) <= chunk_words:
            units.append((i, par))
        else:
            units.extend((i, p) for p in _split_long(par, chunk_words))
    chunks: list[Chunk] = []
    cur: list[tuple[int, str]] = []

    def flush() -> None:
        if not cur:
            return
        n = len(chunks)
        first, last = cur[0][0] + 1, cur[-1][0] + 1
        loc = f"{doc.title}, paragraph {first}" + (f"-{last}" if last != first else "")
        chunks.append(
            Chunk(
                chunk_id=f"{doc.source_id}:{key[:12]}:{n}",
                source_id=f"{doc.source_id}:{doc.doc_id}",
                source_hash=h,
                title=doc.title,
                text="\n".join(t for _, t in cur),
                location=loc,
                license=doc.license,
            )
        )
        cur.clear()

    count = 0
    for unit in units:
        w = len(unit[1].split())
        if cur and count + w > chunk_words:
            flush()
            count = 0
        cur.append(unit)
        count += w
    flush()
    return chunks


# --- sources -------------------------------------------------------------------------------------


def _jsonl_zst(src: RetrievalSource) -> Iterator[Document]:
    import zstandard

    with open(src.path, "rb") as fh:
        reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), "utf-8")
        for line in reader:
            d = json.loads(line)
            title = (d.get("meta") or {}).get("title") or str(d["id"])
            yield Document(src.id, str(d["id"]), title, d["text"], src.license)


def _markdown_dir(src: RetrievalSource) -> Iterator[Document]:
    for p in sorted(Path(src.path).glob("*.md")):
        text = p.read_text(encoding="utf-8")
        m = re.search(r"^#\s+(.+)$", text, re.M)
        title = m.group(1).strip() if m else p.stem
        body = text[: m.start()] + text[m.end() :] if m else text
        yield Document(src.id, p.stem, title, body, src.license)


def iter_documents(src: RetrievalSource) -> Iterator[Document]:
    if src.kind == "jsonl_zst":
        yield from _jsonl_zst(src)
    elif src.kind == "markdown_dir":
        yield from _markdown_dir(src)
    else:  # validated in config
        raise ValueError(f"unknown source kind {src.kind!r}")


def _file_sha(path: Path) -> str:
    if path.is_dir():
        h = hashlib.sha256()
        for p in sorted(path.glob("*.md")):
            h.update(p.name.encode())
            h.update(p.read_bytes())
        return h.hexdigest()
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ingest(cfg: RetrievalConfig) -> tuple[list[Chunk], list[dict]]:
    """All chunks from all sources, plus a per-source record for the index manifest."""
    chunks: list[Chunk] = []
    records = []
    for src in cfg.sources:
        n_docs = n_chunks = 0
        for doc in iter_documents(src):
            cs = chunk_document(doc, cfg.chunk_words)
            if cs:
                n_docs += 1
                n_chunks += len(cs)
                chunks.extend(cs)
        records.append(
            {
                "id": src.id,
                "kind": src.kind,
                "path": src.path,
                "sha256": _file_sha(Path(src.path)),
                "license": src.license,
                "documents": n_docs,
                "chunks": n_chunks,
            }
        )
    seen: set[str] = set()
    for c in chunks:
        if c.chunk_id in seen:
            raise ValueError(f"duplicate chunk id {c.chunk_id}")
        seen.add(c.chunk_id)
    return chunks, records


def chunk_dict(c: Chunk) -> dict:
    return asdict(c)


def main(argv: list[str] | None = None) -> int:
    from cheme_slm.retrieval.index import build_index

    ap = argparse.ArgumentParser(description="Ingest permitted references and build the index.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_application_config(args.config).retrieval
    chunks, records = ingest(cfg)
    index = build_index(
        chunks, k1=cfg.bm25_k1, b=cfg.bm25_b, title_weight=cfg.title_weight, sources=records
    )
    out = index.save(Path(cfg.index_dir))
    print(json.dumps({"index_dir": str(out), **index.manifest}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
