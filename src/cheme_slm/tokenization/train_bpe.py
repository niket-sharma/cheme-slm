"""Train the project BPE tokenizer on a sample of the **training split only** (F3-03).

    uv run python -m cheme_slm.tokenization.train_bpe --config configs/tokenizer.yaml

The sample follows `sample.bucket_weights`, and within a bucket each source contributes in
proportion to its train bytes (from the F3-02 audit). Documents are chosen by a seeded hash of
their id, so the sample is reproducible. The result goes to `out_dir` with a metadata file
recording the sample and settings. An existing tokenizer is never overwritten without
`--force`: it is frozen once shards are built from it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import tokenizers
import yaml
from tokenizers import Tokenizer, pre_tokenizers, trainers

from cheme_slm.contracts import SPECIAL_TOKENS, tokenizer_hash
from cheme_slm.data.fetch import iter_snapshot
from cheme_slm.data.sources import load_sources
from cheme_slm.tokenization.adapter import META_FILE, TOKENIZER_FILE, build_tokenizer


def load_config(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text())
    for key in ("out_dir", "split_dir", "audit", "vocab_size", "min_frequency",
                "pretokenize_regex", "sample", "evaluate"):  # fmt: skip
        if key not in cfg:
            raise ValueError(f"{path}: missing {key!r}")
    w = cfg["sample"]["bucket_weights"]
    if abs(sum(w.values()) - 1.0) > 1e-9:
        raise ValueError(f"{path}: sample.bucket_weights must sum to 1, got {sum(w.values())}")
    if cfg["vocab_size"] <= len(SPECIAL_TOKENS) + 256:
        raise ValueError(f"{path}: vocab_size too small for bytes + special tokens")
    return cfg


def train_tokenizer(
    texts: Iterable[str], vocab_size: int, pretokenize_regex: str, min_frequency: int
) -> Tokenizer:
    tok = build_tokenizer(pretokenize_regex)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def _u(seed: int, ident: str) -> float:
    h = hashlib.blake2b(f"{seed}\0{ident}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2**64


def source_targets(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per source: bucket, train bytes available, target sample bytes, selection probability."""
    audit = json.loads(Path(cfg["audit"]).read_text())
    bucket_of = {s.id: s.bucket for s in load_sources(Path(audit["config"])).sources}
    total = cfg["sample"]["total_bytes"]
    weights = cfg["sample"]["bucket_weights"]
    out = {}
    for sid, st in audit["sources"].items():
        b = bucket_of[sid]
        avail = st["train_bytes"]
        bucket_bytes = audit["buckets"][b]["train_bytes"]
        if not avail or b not in weights:
            continue
        target = weights[b] * total * avail / bucket_bytes
        out[sid] = {
            "bucket": b,
            "train_bytes": avail,
            "target_bytes": int(target),
            "p": min(1.0, target / avail),
        }
    return out


def iter_sample(cfg: dict[str, Any], stats: dict[str, Any]) -> Iterator[str]:
    """Yield sampled training documents; fills ``stats`` with bytes/docs per source."""
    seed = cfg["sample"]["seed"]
    max_chars = cfg["sample"]["max_doc_chars"]
    digest = hashlib.sha256()
    for sid, t in source_targets(cfg).items():
        path = Path(cfg["split_dir"]) / sid / "train.jsonl.zst"
        got = docs = 0
        t0 = time.time()
        for rec in iter_snapshot(path):
            if got >= t["target_bytes"]:
                break
            if _u(seed, rec["id"]) >= t["p"]:
                continue
            text = rec["text"][:max_chars]
            got += len(text.encode("utf-8"))
            docs += 1
            digest.update(rec["id"].encode() + b"\0")
            yield text
        stats[sid] = {**t, "sampled_bytes": got, "sampled_docs": docs}
        print(f"{time.strftime('%H:%M:%S')} sample {sid}: {got / 1e6:.1f} MB from {docs} docs "
              f"({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)  # fmt: skip
    stats["_sample_id_sha256"] = digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--force", action="store_true", help="overwrite a frozen tokenizer")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(cfg["out_dir"])
    if out.exists() and not args.force:
        print(f"{out} exists and is frozen; pass --force to retrain", file=sys.stderr)
        return 1

    stats: dict[str, Any] = {}
    t0 = time.time()
    tok = train_tokenizer(
        iter_sample(cfg, stats), cfg["vocab_size"], cfg["pretokenize_regex"], cfg["min_frequency"]
    )
    elapsed = time.time() - t0
    if tok.get_vocab_size(with_added_tokens=True) != cfg["vocab_size"]:
        print(f"trained vocab {tok.get_vocab_size()} != {cfg['vocab_size']}", file=sys.stderr)
        return 1

    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    tok.save(str(tmp / TOKENIZER_FILE))
    sample_sha = stats.pop("_sample_id_sha256")
    meta = {
        "config": str(args.config),
        "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "vocab_size": cfg["vocab_size"],
        "min_frequency": cfg["min_frequency"],
        "pretokenize_regex": cfg["pretokenize_regex"],
        "special_tokens": list(SPECIAL_TOKENS),
        "sample": {
            "seed": cfg["sample"]["seed"],
            "max_doc_chars": cfg["sample"]["max_doc_chars"],
            "bucket_weights": cfg["sample"]["bucket_weights"],
            "sampled_bytes": sum(s["sampled_bytes"] for s in stats.values()),
            "doc_id_sha256": sample_sha,
            "per_source": stats,
        },
        "tokenizers_version": tokenizers.__version__,
        "train_seconds": round(elapsed),
    }
    (tmp / META_FILE).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    print(f"saved {out} ({elapsed:.0f}s), hash {tokenizer_hash(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
