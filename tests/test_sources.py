import gzip
import json
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from cheme_slm.data import fetch
from cheme_slm.data.normalize import keyword_hits, normalize_text
from cheme_slm.data.sources import Source, SourceConfigError, load_sources, parse_sources

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "sources.yaml"


# --- registry ------------------------------------------------------------------------------------


def test_shipped_sources_config_is_valid():
    cfg = load_sources(CONFIG)
    assert set(cfg.buckets) == {"web", "science", "cheme_reference", "code", "math"}
    targets = cfg.token_targets()
    assert all(t > 0 for t in targets.values())
    assert 2.5e9 <= sum(targets.values()) <= 3.5e9, "pool target is ~3B tokens (fast plan §3)"
    for s in cfg.sources:
        assert s.license in cfg.allowed_licenses


def _raw():
    return yaml.safe_load(CONFIG.read_text())


def test_unknown_license_rejected():
    raw = _raw()
    raw["sources"][0]["license"] = "Unknown"
    with pytest.raises(SourceConfigError, match="not in allowed_licenses"):
        parse_sources(raw)


def test_unknown_bucket_rejected():
    raw = _raw()
    raw["sources"][0]["bucket"] = "misc"
    with pytest.raises(SourceConfigError, match="bucket"):
        parse_sources(raw)


def test_duplicate_id_rejected():
    raw = _raw()
    raw["sources"][1]["id"] = raw["sources"][0]["id"]
    with pytest.raises(SourceConfigError, match="duplicate"):
        parse_sources(raw)


def test_hf_revision_must_be_commit_sha():
    raw = _raw()
    raw["sources"][0]["revision"] = "main"
    with pytest.raises(SourceConfigError, match="40-hex"):
        parse_sources(raw)


def test_named_filter_resolves_with_override():
    cfg = load_sources(CONFIG)
    pes2o = next(s for s in cfg.sources if s.id == "pes2o_v2")
    assert pes2o.filter is not None and pes2o.filter.min_distinct == 3
    assert "distillation" in pes2o.filter.any_of


# --- normalization -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "ΔH°rxn = −285.8 kJ/mol at 298.15 K",
        "k = 1.2 × 10^-3 s^-1; Ea = 50 kJ·mol⁻¹",
        "CO₂ + H₂O ⇌ H₂CO₃",
        "| T (K) | P (kPa) |\n|---|---|\n| 300 | 101.3 |",
        "x_i^2 - 2*x_i + 1 = 0",
        "Re = ρvD/μ ≈ 4000 → turbulent",
    ],
)
def test_normalize_preserves_equations_units_tables(text):
    assert normalize_text(text) == text


def test_normalize_fixes_whitespace_and_control_chars():
    raw = "a\r\nb  \t\n\n\n\nc\x00\x07d e﻿\n"
    assert normalize_text(raw) == "a\nb\n\nc" + "d e"
    assert normalize_text("") == ""


def test_normalize_nfc():
    decomposed = "é"  # e + combining acute
    assert normalize_text(decomposed) == "é"


def test_keyword_hits_counts_distinct():
    assert (
        keyword_hits(
            "Distillation column; distillation tray; reactor", ["distillation", "reactor", "pump"]
        )
        == 2
    )


# --- fetch mechanics (offline) -------------------------------------------------------------------


def _src(**kw) -> Source:
    base = dict(
        id="t",
        bucket="web",
        kind="hf_files",
        repo="x/y",
        revision="0" * 40,
        license="MIT",
        token_target=1,
        max_text_bytes=10**9,
        format="parquet",
        text_field="text",
        id_field="id",
    )
    base.update(kw)
    return Source(**base)


def _long(s, n=300):
    return (s + " ") * (n // (len(s) + 1) + 1)


def test_parquet_roundtrip_filter_and_bounds(tmp_path):
    texts = [_long("plain prose"), _long("distillation reactor catalyst text"), "short"]
    pq.write_table(pa.table({"text": texts, "id": ["a", "b", "c"]}), tmp_path / "f.parquet")
    src = _src()
    out = tmp_path / "out.jsonl.zst"
    marker = fetch.write_records(
        fetch.iter_records(tmp_path / "f.parquet", src),
        src,
        out,
        "f",
        min_chars=200,
        byte_budget=10**9,
    )
    assert marker["records"] == 2 and marker["seen"] == 3 and not marker["truncated"]
    recs = list(fetch.iter_snapshot(out))
    assert [r["id"] for r in recs] == ["t/a", "t/b"]
    assert recs[0]["bucket"] == "web" and recs[0]["source"] == "t"
    assert fetch.done_path(out).exists()

    # keyword filter keeps only the chemistry record
    from cheme_slm.data.sources import KeywordFilter

    fsrc = _src(filter=KeywordFilter(("distillation", "reactor", "catalyst"), 3))
    out2 = tmp_path / "out2.jsonl.zst"
    marker = fetch.write_records(
        fetch.iter_records(tmp_path / "f.parquet", fsrc),
        fsrc,
        out2,
        "f",
        min_chars=200,
        byte_budget=10**9,
    )
    assert marker["records"] == 1

    # byte budget truncates
    out3 = tmp_path / "out3.jsonl.zst"
    marker = fetch.write_records(
        fetch.iter_records(tmp_path / "f.parquet", src),
        src,
        out3,
        "f",
        min_chars=200,
        byte_budget=10,
    )
    assert marker["records"] == 1 and marker["truncated"]


def test_jsonl_gz_iter(tmp_path):
    p = tmp_path / "f.json.gz"
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"id": 1, "text": "hello"}) + "\n\n")
        fh.write(json.dumps({"id": 2, "text": "world"}) + "\n")
    src = _src(format="jsonl_gz")
    rows = list(fetch.iter_records(p, src))
    assert [r["id"] for r in rows] == ["1", "2"] and rows[1]["row"] == 2


def test_repo_files_iteration_and_ipynb(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("print(1)\n")
    (tmp_path / "pkg" / "big.py").write_text("x" * 2000)
    (tmp_path / "pkg" / "bin.py").write_bytes(b"\x00\x01")
    (tmp_path / "pkg" / "skip.c").write_text("int x;")
    nb = {
        "cells": [
            {"cell_type": "markdown", "source": ["# Title"]},
            {"cell_type": "code", "source": ["y = 2"]},
        ]
    }
    (tmp_path / "pkg" / "n.ipynb").write_text(json.dumps(nb))
    recs = list(fetch.iter_repo_files(tmp_path, ("*.py", "*.ipynb"), 1000, "repo"))
    ids = sorted(r["id"] for r in recs)
    assert ids == ["pkg/a.py", "pkg/n.ipynb"]
    nb_text = next(r for r in recs if r["id"] == "pkg/n.ipynb")["text"]
    assert nb_text.startswith("# repo/pkg/n.ipynb\n# Title") and "```python\ny = 2\n```" in nb_text


def test_full_fetch_resumes_and_respects_budget(tmp_path, monkeypatch):
    """Simulate a two-file HF source with a local 'download'; second run must skip done files."""
    for i, txt in enumerate(["alpha", "beta"]):
        pq.write_table(pa.table({"text": [_long(txt)], "id": [str(i)]}), tmp_path / f"{i}.parquet")
    src = _src(files=("0.parquet", "1.parquet"), max_text_bytes=10**6)
    cfg = load_sources(CONFIG)
    cfg = type(cfg)(
        **{**cfg.__dict__, "raw_dir": str(tmp_path / "raw"), "cache_dir": str(tmp_path / "cache")}
    )
    calls = []

    def fake_download(s, filename, cache_dir):
        calls.append(filename)
        return tmp_path / filename

    monkeypatch.setattr(fetch, "download_file", fake_download)
    prog = fetch.fetch_source_full(src, cfg)
    assert prog.files_done == 2 and prog.records == 2 and calls == ["0.parquet", "1.parquet"]
    prog2 = fetch.fetch_source_full(src, cfg)
    assert calls == ["0.parquet", "1.parquet"], "done files must not be downloaded again"
    assert prog2.files_done == 2

    # tight budget: second file never downloaded
    src_small = _src(id="s", files=("0.parquet", "1.parquet"), max_text_bytes=100)
    calls.clear()
    prog3 = fetch.fetch_source_full(src_small, cfg)
    assert calls == ["0.parquet"] and prog3.files_done == 1


def test_git_clone_shallow_and_records(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    (repo / "m.py").write_text("def f():\n    return 1\n" * 10)
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
    }
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "-m", "x"],
        check=True,
        env={**env, "PATH": "/usr/bin:/bin"},
    )
    subprocess.run(["git", "-C", str(repo), "tag", "v1"], check=True)
    src = _src(
        id="c",
        kind="git",
        repo=str(repo),
        revision="v1",
        include=("*.py",),
        format=None,
        text_field=None,
        id_field=None,
    )
    cfg = load_sources(CONFIG)
    cfg = type(cfg)(
        **{**cfg.__dict__, "raw_dir": str(tmp_path / "raw"), "cache_dir": str(tmp_path / "cache")}
    )
    assert fetch.git_ref_resolves(src)
    prog = fetch.fetch_source_full(src, cfg)
    assert prog.records == 1
    rec = next(fetch.iter_snapshot(tmp_path / "raw" / "c" / "repo.jsonl.zst"))
    assert rec["text"].startswith("# repo/m.py\n")
