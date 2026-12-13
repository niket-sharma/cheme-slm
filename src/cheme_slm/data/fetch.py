"""Bounded, resumable fetch of raw sources into normalized snapshots (F3-01).

    uv run python -m cheme_slm.data.fetch --config configs/sources.yaml --smoke
    uv run python -m cheme_slm.data.fetch --config configs/sources.yaml [--only id,id]

Output layout (full mode): `<raw_dir>/<source_id>/<file-stem>.jsonl.zst` plus a `.done` JSON
marker per file and `progress.json` per source. A file with a `.done` marker is never
reprocessed, so an interrupted fetch resumes at the next file. Writing stops once a source's
`max_text_bytes` of normalized text is reached.

Record schema (one JSON object per line):
    {"id": str, "source": str, "bucket": str, "text": str, "meta": {...}}
"""

from __future__ import annotations

import argparse
import fnmatch
import gzip
import io
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import zstandard as zstd

from cheme_slm.data.normalize import keyword_hits, normalize_text
from cheme_slm.data.sources import Source, SourcesConfig, load_sources

Record = dict[str, Any]


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# --- snapshot I/O --------------------------------------------------------------------------------


class SnapshotWriter:
    """Writes records as zstd-compressed JSONL; `close()` leaves a `.done` marker."""

    def __init__(self, path: Path):
        self.path = path
        self.tmp = path.with_suffix(path.suffix + ".tmp")
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.tmp, "wb")
        self._z = zstd.ZstdCompressor(level=6).stream_writer(self._fh)
        self.records = 0
        self.text_bytes = 0

    def write(self, rec: Record) -> int:
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        self._z.write(line.encode("utf-8"))
        n = len(rec["text"].encode("utf-8"))
        self.records += 1
        self.text_bytes += n
        return n

    def close(self, extra: dict[str, Any] | None = None) -> None:
        self._z.close()
        self._fh.close()
        os.replace(self.tmp, self.path)
        marker = {"records": self.records, "text_bytes": self.text_bytes, **(extra or {})}
        done_path(self.path).write_text(json.dumps(marker))


def done_path(snapshot: Path) -> Path:
    return snapshot.with_name(snapshot.name + ".done")


def iter_snapshot(path: str | Path) -> Iterator[Record]:
    with open(path, "rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as z:
        for line in io.TextIOWrapper(z, encoding="utf-8"):
            if line.strip():
                yield json.loads(line)


# --- record iterators ----------------------------------------------------------------------------


def iter_parquet(
    fobj: IO[bytes] | str | Path, src: Source, batch_size: int = 1024
) -> Iterator[Record]:
    import pyarrow.parquet as pq

    cols = [c for c in (src.text_field, src.id_field, src.title_field) if c]
    pf = pq.ParquetFile(fobj)
    row = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        d = batch.to_pydict()
        n = len(d[src.text_field])
        for i in range(n):
            yield {
                "text": d[src.text_field][i],
                "id": str(d[src.id_field][i]) if src.id_field else None,
                "title": d[src.title_field][i] if src.title_field else None,
                "row": row + i,
            }
        row += n


def iter_jsonl_gz(fobj: IO[bytes] | str | Path, src: Source) -> Iterator[Record]:
    opener = gzip.open(fobj, "rb") if isinstance(fobj, (str, Path)) else gzip.GzipFile(fileobj=fobj)
    with opener as gz:
        for row, line in enumerate(gz):
            if not line.strip():
                continue
            d = json.loads(line)
            yield {
                "text": d.get(src.text_field),
                "id": str(d[src.id_field]) if src.id_field and src.id_field in d else None,
                "title": d.get(src.title_field) if src.title_field else None,
                "row": row,
            }


def iter_records(fobj: IO[bytes] | str | Path, src: Source) -> Iterator[Record]:
    if src.format == "parquet":
        return iter_parquet(fobj, src)
    if src.format == "jsonl_gz":
        return iter_jsonl_gz(fobj, src)
    raise ValueError(f"unsupported format {src.format!r}")


# --- filtering and normalization -----------------------------------------------------------------


def accept(text: str, title: str | None, src: Source, min_chars: int) -> bool:
    if len(text) < min_chars:
        return False
    if src.filter is None:
        return True
    hay = text if title is None else f"{title}\n{text}"
    return keyword_hits(hay, list(src.filter.any_of)) >= src.filter.min_distinct


def to_record(raw: Record, src: Source, file_label: str, min_chars: int) -> Record | None:
    text = raw.get("text")
    if not isinstance(text, str):
        return None
    text = normalize_text(text)
    title = raw.get("title")
    if not accept(text, title, src, min_chars):
        return None
    rid = raw.get("id") or f"{file_label}:{raw.get('row')}"
    meta: dict[str, Any] = {"file": file_label, "row": raw.get("row")}
    if title:
        meta["title"] = title
    return {
        "id": f"{src.id}/{rid}",
        "source": src.id,
        "bucket": src.bucket,
        "text": text,
        "meta": meta,
    }


def write_records(
    records: Iterable[Record],
    src: Source,
    out: Path,
    file_label: str,
    *,
    min_chars: int,
    byte_budget: int,
    max_records: int | None = None,
) -> dict[str, Any]:
    """Normalize, filter and write until the file ends or a bound is hit. Returns the marker."""
    w = SnapshotWriter(out)
    seen = kept = 0
    truncated = False
    for raw in records:
        seen += 1
        rec = to_record(raw, src, file_label, min_chars)
        if rec is None:
            continue
        w.write(rec)
        kept += 1
        if w.text_bytes >= byte_budget or (max_records is not None and kept >= max_records):
            truncated = True
            break
    w.close({"seen": seen, "truncated": truncated, "source": src.id, "file": file_label})
    return json.loads(done_path(out).read_text())


# --- code repositories ---------------------------------------------------------------------------


def _ipynb_text(raw: bytes) -> str | None:
    try:
        nb = json.loads(raw)
        parts = []
        for cell in nb.get("cells", []):
            src = "".join(cell.get("source", []))
            if cell.get("cell_type") == "markdown":
                parts.append(src)
            elif cell.get("cell_type") == "code":
                parts.append("```python\n" + src + "\n```")
        return "\n\n".join(parts)
    except Exception:  # noqa: BLE001
        return None


def iter_repo_files(
    root: Path, include: tuple[str, ...], max_file_bytes: int, repo_label: str
) -> Iterator[Record]:
    for p in sorted(root.rglob("*")):
        if not p.is_file() or ".git" in p.parts:
            continue
        rel = p.relative_to(root).as_posix()
        if not any(fnmatch.fnmatch(p.name, g) for g in include):
            continue
        if p.stat().st_size > max_file_bytes:
            continue
        raw = p.read_bytes()
        if b"\x00" in raw:
            continue
        if p.suffix == ".ipynb":
            text = _ipynb_text(raw)
        else:
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
        if text is None:
            continue
        yield {"text": f"# {repo_label}/{rel}\n{text}", "id": rel, "title": None, "row": None}


def clone_repo(src: Source, cache_dir: Path) -> Path:
    dest = cache_dir / "git" / src.id
    if (dest / ".git").exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"[{src.id}] cloning {src.repo}@{src.revision}")
    subprocess.run(
        ["git", "clone", "--quiet", "--depth", "1", "--branch", src.revision, src.repo, str(dest)],
        check=True,
    )
    return dest


def git_ref_resolves(src: Source) -> bool:
    r = subprocess.run(
        ["git", "ls-remote", "--tags", "--heads", src.repo, src.revision, f"{src.revision}^{{}}"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    return r.returncode == 0 and bool(r.stdout.strip())


# --- Hugging Face acquisition --------------------------------------------------------------------


def resolve_files(src: Source) -> list[str]:
    if src.files:
        return list(src.files)
    from huggingface_hub import HfApi

    names = HfApi().list_repo_files(src.repo, revision=src.revision, repo_type="dataset")
    files = sorted(f for f in names if fnmatch.fnmatch(f, src.files_glob or ""))
    if not files:
        raise RuntimeError(f"[{src.id}] files_glob {src.files_glob!r} matched nothing")
    return files


def download_file(src: Source, filename: str, cache_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            src.repo, filename, revision=src.revision, repo_type="dataset", cache_dir=str(cache_dir)
        )
    )


def open_remote(src: Source, filename: str) -> IO[bytes]:
    """Seekable, range-request-backed handle; used by smoke mode to avoid full downloads."""
    from huggingface_hub import HfFileSystem

    return HfFileSystem().open(f"datasets/{src.repo}@{src.revision}/{filename}", "rb")


# --- orchestration -------------------------------------------------------------------------------


@dataclass
class SourceProgress:
    text_bytes: int = 0
    records: int = 0
    files_done: int = 0

    @classmethod
    def load(cls, path: Path) -> SourceProgress:
        if path.exists():
            return cls(**json.loads(path.read_text()))
        return cls()

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.__dict__))
        os.replace(tmp, path)


def file_stem(filename: str) -> str:
    return (
        Path(filename).name.replace(".parquet", "").replace(".json.gz", "").replace(".jsonl.gz", "")
    )


def fetch_source_full(src: Source, cfg: SourcesConfig) -> SourceProgress:
    out_dir = Path(cfg.raw_dir) / src.id
    out_dir.mkdir(parents=True, exist_ok=True)
    prog_path = out_dir / "progress.json"
    prog = SourceProgress.load(prog_path)
    cache = Path(cfg.cache_dir)

    if src.kind == "git":
        out = out_dir / "repo.jsonl.zst"
        if done_path(out).exists():
            log(f"[{src.id}] already done")
            return prog
        root = clone_repo(src, cache)
        label = src.repo.rstrip("/").rsplit("/", 1)[-1]
        marker = write_records(
            iter_repo_files(root, src.include, cfg.max_file_bytes_code, label),
            src,
            out,
            "repo",
            min_chars=cfg.min_text_chars // 4,  # code files are legitimately short
            byte_budget=src.max_text_bytes,
        )
        prog.text_bytes += marker["text_bytes"]
        prog.records += marker["records"]
        prog.files_done += 1
        prog.save(prog_path)
        log(f"[{src.id}] {marker['records']} files, {marker['text_bytes'] / 1e6:.1f} MB text")
        return prog

    for filename in resolve_files(src):
        out = out_dir / (file_stem(filename) + ".jsonl.zst")
        if done_path(out).exists():
            continue
        remaining = src.max_text_bytes - prog.text_bytes
        if remaining <= 0:
            log(f"[{src.id}] byte budget reached ({prog.text_bytes / 1e9:.2f} GB); stopping")
            break
        log(f"[{src.id}] downloading {filename}")
        local = download_file(src, filename, cache)
        log(f"[{src.id}] processing {filename}")
        marker = write_records(
            iter_records(local, src),
            src,
            out,
            file_stem(filename),
            min_chars=cfg.min_text_chars,
            byte_budget=remaining,
        )
        prog.text_bytes += marker["text_bytes"]
        prog.records += marker["records"]
        prog.files_done += 1
        prog.save(prog_path)
        log(
            f"[{src.id}] {filename}: kept {marker['records']}/{marker['seen']}, "
            f"{marker['text_bytes'] / 1e6:.1f} MB (total {prog.text_bytes / 1e9:.2f} GB)"
        )
    return prog


def fetch_source_smoke(src: Source, cfg: SourcesConfig) -> dict[str, Any]:
    out_dir = Path(cfg.smoke.out_dir) / src.id
    if src.kind == "git":
        ok = git_ref_resolves(src)
        return {
            "source": src.id,
            "ok": ok,
            "detail": f"git ref {src.revision} " + ("resolves" if ok else "MISSING"),
        }
    filename = resolve_files(src)[0]
    out = out_dir / (file_stem(filename) + ".jsonl.zst")
    with open_remote(src, filename) as fobj:
        marker = write_records(
            iter_records(fobj, src),
            src,
            out,
            file_stem(filename),
            min_chars=cfg.min_text_chars,
            byte_budget=cfg.smoke.max_text_bytes_per_source,
            max_records=cfg.smoke.max_records_per_source,
        )
    ok = marker["records"] > 0
    return {
        "source": src.id,
        "ok": ok,
        "detail": (
            f"{filename}: kept {marker['records']}/{marker['seen']} records, "
            f"{marker['text_bytes'] / 1e3:.0f} kB"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--smoke", action="store_true", help="bounded sample per source, no full downloads"
    )
    ap.add_argument("--only", default="", help="comma-separated source ids")
    args = ap.parse_args(argv)
    cfg = load_sources(args.config)
    only = {s for s in args.only.split(",") if s}
    sources = [s for s in cfg.sources if not only or s.id in only]
    if only and len(sources) != len(only):
        print(f"unknown source ids: {sorted(only - {s.id for s in sources})}")
        return 2

    if args.smoke:
        results = []
        for src in sources:
            try:
                r = fetch_source_smoke(src, cfg)
            except Exception as e:  # noqa: BLE001
                r = {"source": src.id, "ok": False, "detail": f"{type(e).__name__}: {e}"}
            log(f"[{'ok' if r['ok'] else 'FAIL'}] {r['source']:<24} {r['detail']}")
            results.append(r)
        all_ok = all(r["ok"] for r in results)
        print("smoke OK" if all_ok else "smoke FAILED")
        return 0 if all_ok else 1

    for src in sources:
        try:
            fetch_source_full(src, cfg)
        except Exception as e:  # noqa: BLE001
            log(f"[{src.id}] FAILED: {type(e).__name__}: {e}")
            return 1
    log("fetch complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
