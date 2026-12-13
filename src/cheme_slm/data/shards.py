"""Build uint16 token shards from the F3-02 split with the frozen tokenizer (F3-04).

    uv run python -m cheme_slm.data.shards --build --config configs/sources.yaml

For each bucket and split, every document is encoded and followed by EOS. Documents from all
of the bucket's sources are shuffled together (seeded), so reading a bucket sequentially already
interleaves its sources. Output under `shards.out_dir`:

    <bucket>/<split>/<bucket>_<split>_NNNN.bin   uint16 tokens
    <bucket>/<split>/<bucket>_<split>_NNNN.idx   int64 document start offsets, plus the end
    manifest.json                                contracts.ShardManifest + build summary

The manifest pins the tokenizer hash; the loader refuses shards built with another tokenizer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from cheme_slm.contracts import MANIFEST_VERSION, SHARD_DTYPE, ShardInfo, ShardManifest
from cheme_slm.data.fetch import iter_snapshot
from cheme_slm.data.sources import load_sources
from cheme_slm.tokenization.adapter import ChemeTokenizer

SPLITS = ("train", "val")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def open_shard(root: Path, info: ShardInfo) -> tuple[np.ndarray, np.ndarray]:
    """Memory-map a shard's tokens and load its document offsets."""
    path = Path(root) / info.path
    toks = np.memmap(path, dtype=np.uint16, mode="r")
    offs = np.fromfile(path.with_suffix(".idx"), dtype=np.int64)
    return toks, offs


def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def _load_cfg(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text())
    sh = raw.get("shards")
    if not isinstance(sh, dict):
        raise ValueError(f"{path}: missing 'shards' section")
    for k in ("out_dir", "tokenizer_dir", "shard_tokens", "encode_batch_docs", "shuffle_seed"):
        if k not in sh:
            raise ValueError(f"{path}: shards is missing {k!r}")
    if "split" not in raw or "out_dir" not in raw["split"]:
        raise ValueError(f"{path}: missing split.out_dir")
    return raw


def _encode_source(tok: ChemeTokenizer, path: Path, out_bin: Path, batch_docs: int) -> np.ndarray:
    """Encode one split file to `out_bin` (tokens + EOS per doc); return doc start offsets."""
    offsets = [0]
    eos = tok.eos_id
    with open(out_bin, "wb") as fh:
        batch: list[str] = []

        def flush() -> None:
            for ids in tok.encode_batch(batch):
                arr = np.asarray(ids + [eos], dtype=np.uint16)
                arr.tofile(fh)
                offsets.append(offsets[-1] + len(arr))
            batch.clear()

        for rec in iter_snapshot(path):
            batch.append(rec["text"])
            if len(batch) >= batch_docs:
                flush()
        if batch:
            flush()
    return np.asarray(offsets, dtype=np.int64)


def _write_atomic(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        arr.tofile(fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _build_bucket_split(
    tok: ChemeTokenizer,
    sources: list[str],
    bucket: str,
    split: str,
    split_dir: Path,
    out_dir: Path,
    shard_tokens: int,
    batch_docs: int,
    seed: int,
) -> tuple[list[ShardInfo], dict[str, int]]:
    tmp_dir = out_dir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    parts: list[tuple[np.ndarray, np.ndarray]] = []
    for sid in sources:
        src = split_dir / sid / f"{split}.jsonl.zst"
        if not src.exists():
            continue
        t0 = time.time()
        tmp_bin = tmp_dir / f"{sid}_{split}.bin"
        offs = _encode_source(tok, src, tmp_bin, batch_docs)
        if len(offs) == 1:  # no documents (e.g. a source whose groups all went to train)
            tmp_bin.unlink()
            continue
        parts.append((np.memmap(tmp_bin, dtype=np.uint16, mode="r"), offs))
        _log(f"encoded {sid}/{split}: {len(offs) - 1:,} docs, {offs[-1] / 1e6:.1f}M tokens "
             f"({time.time() - t0:.0f}s)")  # fmt: skip
    if not parts:
        return [], {"docs": 0, "tokens": 0}

    # Global document list (part, start, end), shuffled with a seed tied to bucket and split.
    part_ids = np.concatenate([np.full(len(o) - 1, i, dtype=np.int32) for i, (_, o) in
                               enumerate(parts)])  # fmt: skip
    starts = np.concatenate([o[:-1] for _, o in parts])
    ends = np.concatenate([o[1:] for _, o in parts])
    rng = np.random.default_rng([seed, zlib.crc32(bucket.encode()), SPLITS.index(split)])
    order = rng.permutation(len(starts))

    infos: list[ShardInfo] = []
    rel_dir = Path(bucket) / split
    (out_dir / rel_dir).mkdir(parents=True, exist_ok=True)
    buf: list[np.ndarray] = []
    lens: list[int] = []
    n_buf = 0

    def flush() -> None:
        nonlocal buf, lens, n_buf
        rel = rel_dir / f"{bucket}_{split}_{len(infos):04d}.bin"
        toks = np.concatenate(buf)
        offs = np.zeros(len(lens) + 1, dtype=np.int64)
        np.cumsum(lens, out=offs[1:])
        _write_atomic(out_dir / rel, toks)
        _write_atomic((out_dir / rel).with_suffix(".idx"), offs)
        infos.append(ShardInfo(str(rel), bucket, split, int(len(toks)), len(lens),
                               sha256_file(out_dir / rel)))  # fmt: skip
        buf, lens, n_buf = [], [], 0

    for j in order:
        toks, _ = parts[part_ids[j]]
        doc = np.asarray(toks[starts[j] : ends[j]])
        buf.append(doc)
        lens.append(len(doc))
        n_buf += len(doc)
        if n_buf >= shard_tokens:
            flush()
    if buf:
        flush()
    for t, _ in parts:
        del t
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return infos, {"docs": int(len(starts)), "tokens": int(sum(i.n_tokens for i in infos))}


def _fingerprint(config_path: Path, raw: dict[str, Any], tok_hash: str) -> str:
    """Identity of the build inputs: config bytes, tokenizer, and split files (size, mtime)."""
    h = hashlib.sha256(Path(config_path).read_bytes())
    h.update(tok_hash.encode())
    for p in sorted(Path(raw["split"]["out_dir"]).glob("*/*.jsonl.zst")):
        st = p.stat()
        h.update(f"{p}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def build(config_path: Path, force: bool = False) -> ShardManifest:
    """Build all shards. An existing build from identical inputs is returned unchanged."""
    raw = _load_cfg(config_path)
    sh = raw["shards"]
    out_dir = Path(sh["out_dir"])
    tok = ChemeTokenizer.load(sh["tokenizer_dir"])
    tok_hash = tok.hash()
    fingerprint = _fingerprint(config_path, raw, tok_hash)
    existing = out_dir / "manifest.json"
    if existing.exists() and not force:
        doc = json.loads(existing.read_text())
        if doc.get("build", {}).get("fingerprint") == fingerprint:
            return ShardManifest.from_dict(doc)  # up to date: nothing to do
        raise FileExistsError(
            f"{existing} was built from different inputs; pass --force to rebuild"
        )
    expected = sh.get("expected_tokenizer_hash")
    if expected and expected != tok_hash:
        raise ValueError(f"tokenizer hash {tok_hash[:12]}… != expected {expected[:12]}…")
    if tok.vocab_size > np.iinfo(np.uint16).max + 1:
        raise ValueError(f"vocab {tok.vocab_size} does not fit uint16")
    srcs = load_sources(Path(config_path))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    infos: list[ShardInfo] = []
    summary: dict[str, dict[str, dict[str, int]]] = {}
    for bucket in srcs.buckets:
        sids = [s.id for s in srcs.sources if s.bucket == bucket]
        for split in SPLITS:
            got, stats = _build_bucket_split(
                tok, sids, bucket, split, Path(raw["split"]["out_dir"]), out_dir,
                int(sh["shard_tokens"]), int(sh["encode_batch_docs"]), int(sh["shuffle_seed"]),
            )  # fmt: skip
            infos += got
            summary.setdefault(bucket, {})[split] = stats

    manifest = ShardManifest(MANIFEST_VERSION, tok_hash, SHARD_DTYPE, tok.eos_id, infos)
    doc = manifest.to_dict()
    doc["build"] = {
        "config": str(config_path),
        "config_sha256": hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
        "shuffle_seed": sh["shuffle_seed"],
        "fingerprint": fingerprint,
        "per_bucket": summary,
    }
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    os.replace(tmp, out_dir / "manifest.json")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", action="store_true", required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    try:
        m = build(args.config, force=args.force)
    except FileExistsError as e:
        print(e, file=sys.stderr)
        return 1
    totals: dict[tuple[str, str], int] = {}
    for s in m.shards:
        totals[(s.bucket, s.split)] = totals.get((s.bucket, s.split), 0) + s.n_tokens
    for (b, sp), n in sorted(totals.items()):
        print(f"{b:16s} {sp:5s} {n / 1e6:10.1f}M tokens")
    print(f"manifest: {len(m.shards)} shards, tokenizer {m.tokenizer_hash[:12]}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())
