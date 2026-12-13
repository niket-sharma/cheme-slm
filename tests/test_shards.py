"""F3-04: building uint16 token shards with document offsets and a tokenizer-pinned manifest."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
import zstandard as zstd

from cheme_slm.contracts import SHARD_DTYPE, ShardManifest, tokenizer_hash
from cheme_slm.data import shards
from cheme_slm.tokenization.adapter import ChemeTokenizer
from cheme_slm.tokenization.train_bpe import train_tokenizer

ROOT = Path(__file__).resolve().parents[1]


def _write_split(path: Path, texts: list[str], source: str, bucket: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zstd.ZstdCompressor().stream_writer(buf, closefd=False) as w:
        for i, t in enumerate(texts):
            rec = {"id": f"{source}/{i}", "source": source, "bucket": bucket, "text": t}
            w.write((json.dumps(rec) + "\n").encode())
    path.write_bytes(buf.getvalue())


DOCS = {
    ("webby", "web"): [f"Web page {i} about heat transfer and pumps." for i in range(60)],
    ("sci_a", "science"): [f"Paper {i}: the rate constant k = {i}.5 1/s." for i in range(25)],
    ("sci_b", "science"): [f"Review {i} of distillation tray efficiency." for i in range(15)],
}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("shards")
    regex = yaml.safe_load((ROOT / "configs" / "tokenizer.yaml").read_text())["pretokenize_regex"]
    corpus = [t for docs in DOCS.values() for t in docs]
    tok = train_tokenizer(corpus * 3, 400, regex, 2)
    (tmp / "tok").mkdir()
    tok.save(str(tmp / "tok" / "tokenizer.json"))
    for (sid, bucket), docs in DOCS.items():
        cut = len(docs) * 4 // 5
        _write_split(tmp / "split" / sid / "train.jsonl.zst", docs[:cut], sid, bucket)
        _write_split(tmp / "split" / sid / "val.jsonl.zst", docs[cut:], sid, bucket)
    # a source with an empty validation split (all its groups hashed to train)
    _write_split(tmp / "split" / "empty_val" / "train.jsonl.zst", ["Lone doc."], "empty_val", "web")
    _write_split(tmp / "split" / "empty_val" / "val.jsonl.zst", [], "empty_val", "web")
    cfg = yaml.safe_load((ROOT / "configs" / "sources.yaml").read_text())
    base = cfg["sources"]
    cfg["sources"] = [
        dict(base[0], id="webby", bucket="web"),
        dict(base[1], id="sci_a", bucket="science"),
        dict(base[1], id="sci_b", bucket="science"),
        dict(base[0], id="empty_val", bucket="web"),
    ]
    cfg["split"]["out_dir"] = str(tmp / "split")
    cfg["shards"].pop("expected_tokenizer_hash", None)  # the test tokenizer is not the frozen one
    cfg["shards"].update(
        out_dir=str(tmp / "out"), tokenizer_dir=str(tmp / "tok"), shard_tokens=200,
        encode_batch_docs=7,
    )  # fmt: skip
    path = tmp / "sources.yaml"
    path.write_text(yaml.safe_dump(cfg))
    manifest = shards.build(path)
    return tmp, path, manifest


def test_manifest_records_tokenizer_and_layout(built):
    tmp, _, m = built
    assert m.tokenizer_hash == tokenizer_hash(tmp / "tok")
    assert m.dtype == SHARD_DTYPE and m.eos_id == 0
    on_disk = ShardManifest.from_dict(json.loads((tmp / "out" / "manifest.json").read_text()))
    assert on_disk == m
    assert {(s.bucket, s.split) for s in m.shards} == {
        ("web", "train"),
        ("web", "val"),
        ("science", "train"),
        ("science", "val"),
    }
    assert any(s.n_tokens <= 200 + 40 for s in m.shards)  # rolled over near shard_tokens
    assert len([s for s in m.shards if s.bucket == "web" and s.split == "train"]) > 1


def test_every_document_present_once_with_eos(built):
    tmp, _, m = built
    tok = ChemeTokenizer.load(tmp / "tok")
    for bucket, split in (("web", "train"), ("science", "train"), ("science", "val")):
        texts = []
        for s in m.shards:
            if (s.bucket, s.split) != (bucket, split):
                continue
            toks, offs = shards.open_shard(tmp / "out", s)
            assert toks.dtype == np.uint16 and len(toks) == s.n_tokens
            assert offs[0] == 0 and offs[-1] == len(toks) and len(offs) == s.n_docs + 1
            for a, b in zip(offs[:-1], offs[1:], strict=True):
                doc = toks[a:b]
                assert doc[-1] == tok.eos_id and tok.eos_id not in doc[:-1]
                texts.append(tok.decode(doc[:-1].tolist()))
        expected = ["Lone doc."] if (bucket, split) == ("web", "train") else []
        for (_sid, b), docs in DOCS.items():
            if b == bucket:
                cut = len(docs) * 4 // 5
                expected += docs[:cut] if split == "train" else docs[cut:]
        assert sorted(texts) == sorted(expected)


def test_documents_are_shuffled_across_sources(built):
    tmp, _, m = built
    tok = ChemeTokenizer.load(tmp / "tok")
    order = []
    for s in m.shards:
        if (s.bucket, s.split) == ("science", "train"):
            toks, offs = shards.open_shard(tmp / "out", s)
            order += [
                tok.decode(toks[a : b - 1].tolist())[:5]
                for a, b in zip(offs[:-1], offs[1:], strict=True)
            ]
    kinds = [o.startswith("Paper") for o in order]
    assert kinds != sorted(kinds) and kinds != sorted(kinds, reverse=True)


def test_shard_checksums(built):
    tmp, _, m = built
    for s in m.shards:
        assert shards.sha256_file(tmp / "out" / s.path) == s.sha256


def test_rebuild_is_deterministic_and_guarded(built):
    tmp, path, m = built
    before = (tmp / "out" / "manifest.json").stat().st_mtime_ns
    assert shards.main(["--build", "--config", str(path)]) == 0  # identical inputs: no-op
    assert (tmp / "out" / "manifest.json").stat().st_mtime_ns == before
    changed = path.read_text().replace("shuffle_seed: 20261213", "shuffle_seed: 1")
    path.write_text(changed)
    assert shards.main(["--build", "--config", str(path)]) == 1  # refuses: inputs differ
    path.write_text(changed.replace("shuffle_seed: 1", "shuffle_seed: 20261213"))
    again = shards.build(path, force=True)
    assert [s.sha256 for s in again.shards] == [s.sha256 for s in m.shards]


def test_build_refuses_tokenizer_mismatch_with_frozen_hash(built, tmp_path):
    tmp, path, _ = built
    cfg = yaml.safe_load(path.read_text())
    cfg["shards"]["expected_tokenizer_hash"] = "0" * 64
    cfg["shards"]["out_dir"] = str(tmp_path / "o")
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="tokenizer hash"):
        shards.build(p)
