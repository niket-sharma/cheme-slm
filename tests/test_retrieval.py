"""F6-01: reference ingestion, chunking, BM25 index and search."""

import json
from pathlib import Path

import pytest

from cheme_slm.config import RetrievalConfig, RetrievalSource, load_application_config
from cheme_slm.retrieval.index import BM25Index, build_index, tokenize
from cheme_slm.retrieval.ingest import (
    Document,
    chunk_document,
    chunk_key,
    doc_hash,
    ingest,
    paragraphs,
)
from cheme_slm.retrieval.search import Retriever

ROOT = Path(__file__).resolve().parents[1]

DOCS = {
    "mass_balance": """# Mass balance

A mass balance, also called a material balance, applies conservation of mass to a system.
At steady state the accumulation term is zero, so what flows in must flow out.

Accumulation = In - Out + Generation - Consumption

## History

Mass balances were used by Lavoisier.

## See also

Energy balance
""",
    "distillation": """# Distillation

Distillation separates the components of a liquid mixture by differences in volatility.
A fractionating column repeats vaporization and condensation on trays.
""",
    "pump": """# Centrifugal pump

A centrifugal pump converts rotational kinetic energy into hydrodynamic energy of the fluid.
""",
    "dup_a": """# Duplicate A

Identical passage about heat exchangers and countercurrent flow arrangements.
""",
    "dup_b": """# Duplicate B

Identical passage about heat exchangers and countercurrent flow arrangements.
""",
}


def _cfg(path: Path, **over) -> RetrievalConfig:
    base = dict(
        index_dir=str(path / "index"),
        sources=(RetrievalSource(id="notes", kind="markdown_dir", path=str(path), license="MIT"),),
        chunk_words=40,
        bm25_k1=1.2,
        bm25_b=0.75,
        title_weight=3,
        top_k=3,
        min_score=0.5,
        min_query_coverage=0.75,
        passage_max_words=80,
        max_source_tokens=600,
    )
    base.update(over)
    return RetrievalConfig(**base)


@pytest.fixture()
def corpus(tmp_path):
    for name, text in DOCS.items():
        (tmp_path / f"{name}.md").write_text(text)
    return tmp_path


@pytest.fixture()
def index(corpus):
    cfg = _cfg(corpus)
    chunks, records = ingest(cfg)
    return build_index(chunks, k1=1.2, b=0.75, title_weight=3, sources=records), cfg


def test_application_config_loads():
    cfg = load_application_config(ROOT / "configs" / "application.yaml")
    assert cfg.retrieval.top_k > 0 and cfg.retrieval.sources


def test_paragraphs_drop_headings_and_back_matter_keep_equations():
    pars = paragraphs(DOCS["mass_balance"].split("\n", 1)[1])
    assert "Accumulation = In - Out + Generation - Consumption" in pars
    assert not any("History" == p or "Energy balance" in p for p in pars)
    assert any("Lavoisier" in p for p in pars)


def test_chunk_ids_are_stable_and_content_addressed():
    doc = Document("notes", "d1", "T", "First paragraph here.\n\nSecond paragraph here.", "MIT")
    a, b = chunk_document(doc, 40), chunk_document(doc, 40)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert a[0].chunk_id == f"notes:{chunk_key(doc)[:12]}:0"
    twin = Document("notes", "d2", "T", doc.text, "MIT")  # same text, another document
    assert chunk_document(twin, 40)[0].chunk_id != a[0].chunk_id
    changed = Document("notes", "d1", "T", doc.text + " More.", "MIT")
    assert chunk_document(changed, 40)[0].chunk_id != a[0].chunk_id
    assert a[0].source_hash == doc_hash(doc.text) and a[0].source_id == "notes:d1"


def test_long_paragraph_splits_at_sentences_within_limit():
    sents = [f"Sentence number {w} has exactly six words." for w in "abcdefghij"]
    doc = Document("s", "d", "T", " ".join(sents), "MIT")
    chunks = chunk_document(doc, 15)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text.split()) <= 15
        assert c.text.endswith(".")  # never cut mid-sentence when sentences fit
    assert " ".join(c.text for c in chunks).split() == doc.text.split()


def test_single_overlong_sentence_is_hard_split():
    doc = Document("s", "d", "T", " ".join(["word"] * 50) + ".", "MIT")
    chunks = chunk_document(doc, 20)
    assert all(len(c.text.split()) <= 20 for c in chunks)
    assert sum(len(c.text.split()) for c in chunks) == 50


def test_tokenize_stems_plurals_and_drops_stop_words():
    assert tokenize("The balances of reactors") == ["balance", "reactor"]
    assert tokenize("Explain what is a pump") == ["pump"]


def test_search_ranks_relevant_document_first(index):
    idx, cfg = index
    r = Retriever(idx, top_k=3, min_score=0.5, min_query_coverage=0.75)
    hits = r.search("What is a material balance at steady state?")
    assert hits and hits[0].title == "Mass balance"
    assert idx.get(hits[0].chunk_id) is not None
    assert hits[0].retrieval_score >= hits[-1].retrieval_score
    assert r.search("How does a fractionating column separate a liquid?")[0].title == "Distillation"


def test_unrelated_query_returns_nothing(index):
    idx, _ = index
    r = Retriever(idx, top_k=3, min_score=0.5, min_query_coverage=0.75)
    assert r.search("Who won the football world cup?") == []
    assert r.search("the of and") == []  # stop words only


def test_partial_match_below_coverage_is_rejected(index):
    idx, _ = index
    r = Retriever(idx, top_k=3, min_score=0.0, min_query_coverage=0.75)
    # "pump" matches but the rare unknown terms carry most of the IDF mass
    assert r.search("pump zorblax quuxifier") == []
    assert r.search("centrifugal pump energy")


def test_identical_passages_returned_once(index):
    idx, _ = index
    r = Retriever(idx, top_k=5, min_score=0.0, min_query_coverage=0.5)
    hits = r.search("heat exchangers countercurrent flow")
    texts = [h.text for h in hits]
    assert len(texts) == len(set(texts)) and len(hits) >= 1


def test_index_round_trip_and_tamper_check(index, tmp_path):
    idx, _ = index
    out = idx.save(tmp_path / "ix")
    loaded = BM25Index.load(out)
    q = "material balance steady state"
    assert (loaded.scores(q)[0] == idx.scores(q)[0]).all()
    assert [c.chunk_id for c in loaded.chunks] == [c.chunk_id for c in idx.chunks]
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["sources"][0]["license"] == "MIT" and manifest["chunks"] == len(idx)
    with open(out / "chunks.jsonl", "a") as fh:
        fh.write("\n")
    with pytest.raises(ValueError, match="manifest"):
        BM25Index.load(out)


def test_ingest_cli_builds_index(corpus, tmp_path):
    import yaml

    from cheme_slm.retrieval import ingest as ing

    app = yaml.safe_load((ROOT / "configs" / "application.yaml").read_text())
    app["retrieval"]["index_dir"] = str(tmp_path / "cli_index")
    app["retrieval"]["sources"] = [
        {"id": "notes", "kind": "markdown_dir", "path": str(corpus), "license": "MIT"}
    ]
    p = tmp_path / "app.yaml"
    p.write_text(yaml.safe_dump(app))
    assert ing.main(["--config", str(p)]) == 0
    assert len(BM25Index.load(tmp_path / "cli_index")) > 0


REAL_INDEX = ROOT / "artifacts" / "retrieval" / "t1"


@pytest.mark.skipif(not REAL_INDEX.exists(), reason="reference index not built")
def test_real_index_finds_mass_balance():
    cfg = load_application_config(ROOT / "configs" / "application.yaml").retrieval
    r = Retriever.from_config(cfg)
    hits = r.search("What is a mass balance?")
    assert hits and hits[0].title == "Mass balance"
    assert all(r.index.get(h.chunk_id) is not None for h in hits)
