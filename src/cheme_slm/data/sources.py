"""Source registry: load and validate `configs/sources.yaml` (F3-01).

uv run python -m cheme_slm.data.sources --validate configs/sources.yaml
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

HF_KINDS = {"hf_files"}
GIT_KINDS = {"git"}
FORMATS = {"parquet", "jsonl_gz"}


class SourceConfigError(ValueError):
    pass


@dataclass(frozen=True)
class KeywordFilter:
    any_of: tuple[str, ...]
    min_distinct: int


@dataclass(frozen=True)
class Source:
    id: str
    bucket: str
    kind: str
    repo: str
    revision: str
    license: str
    token_target: int
    max_text_bytes: int
    license_note: str = ""
    files: tuple[str, ...] = ()
    files_glob: str | None = None
    format: str | None = None
    text_field: str | None = None
    id_field: str | None = None
    title_field: str | None = None
    include: tuple[str, ...] = ()
    filter: KeywordFilter | None = None


@dataclass(frozen=True)
class SmokeConfig:
    max_records_per_source: int
    max_text_bytes_per_source: int
    out_dir: str


@dataclass(frozen=True)
class SourcesConfig:
    version: int
    raw_dir: str
    cache_dir: str
    bytes_per_token_estimate: int
    buckets: tuple[str, ...]
    allowed_licenses: dict[str, str]
    smoke: SmokeConfig
    sources: tuple[Source, ...]
    path: str = ""
    filters: dict[str, Any] = field(default_factory=dict)
    min_text_chars: int = 200
    max_file_bytes_code: int = 1_000_000

    def by_bucket(self) -> dict[str, list[Source]]:
        out: dict[str, list[Source]] = {b: [] for b in self.buckets}
        for s in self.sources:
            out[s.bucket].append(s)
        return out

    def token_targets(self) -> dict[str, int]:
        return {b: sum(s.token_target for s in ss) for b, ss in self.by_bucket().items()}


def _req(d: dict, key: str, where: str) -> Any:
    if key not in d or d[key] is None:
        raise SourceConfigError(f"{where}: missing `{key}`")
    return d[key]


def _resolve_filter(raw: Any, named: dict[str, Any], where: str) -> KeywordFilter | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise SourceConfigError(f"{where}: filter must be a mapping or null")
    base: dict[str, Any] = {}
    if "use" in raw:
        if raw["use"] not in named:
            raise SourceConfigError(f"{where}: unknown filter {raw['use']!r}")
        base = dict(named[raw["use"]])
    base.update({k: v for k, v in raw.items() if k != "use"})
    if base.get("type") != "keyword":
        raise SourceConfigError(f"{where}: only keyword filters are supported")
    any_of = base.get("any_of")
    if not isinstance(any_of, list) or not any_of:
        raise SourceConfigError(f"{where}: filter needs a non-empty any_of list")
    min_distinct = base.get("min_distinct", 1)
    if not isinstance(min_distinct, int) or min_distinct < 1:
        raise SourceConfigError(f"{where}: min_distinct must be a positive integer")
    return KeywordFilter(tuple(str(k) for k in any_of), min_distinct)


def parse_sources(raw: dict[str, Any], path: str = "") -> SourcesConfig:
    for key in (
        "version",
        "raw_dir",
        "cache_dir",
        "buckets",
        "allowed_licenses",
        "smoke",
        "sources",
    ):
        _req(raw, key, "sources.yaml")
    buckets = tuple(raw["buckets"])
    allowed = dict(raw["allowed_licenses"])
    named_filters = dict(raw.get("filters") or {})
    smoke_raw = raw["smoke"]
    smoke = SmokeConfig(
        int(_req(smoke_raw, "max_records_per_source", "smoke")),
        int(_req(smoke_raw, "max_text_bytes_per_source", "smoke")),
        str(_req(smoke_raw, "out_dir", "smoke")),
    )
    sources: list[Source] = []
    seen: set[str] = set()
    for i, s in enumerate(raw["sources"]):
        where = f"sources[{i}]"
        sid = str(_req(s, "id", where))
        where = f"source {sid!r}"
        if sid in seen:
            raise SourceConfigError(f"{where}: duplicate id")
        seen.add(sid)
        bucket = _req(s, "bucket", where)
        if bucket not in buckets:
            raise SourceConfigError(f"{where}: bucket {bucket!r} not in {list(buckets)}")
        lic = _req(s, "license", where)
        if lic not in allowed:
            raise SourceConfigError(
                f"{where}: license {lic!r} is not in allowed_licenses "
                "(unknown permission = excluded)"
            )
        kind = _req(s, "kind", where)
        if kind not in HF_KINDS | GIT_KINDS:
            raise SourceConfigError(f"{where}: unknown kind {kind!r}")
        revision = str(_req(s, "revision", where))
        if kind in HF_KINDS and not (
            len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)
        ):
            raise SourceConfigError(
                f"{where}: HF revision must be a 40-hex commit sha, got {revision!r}"
            )
        token_target = int(_req(s, "token_target", where))
        max_bytes = int(_req(s, "max_text_bytes", where))
        if token_target <= 0 or max_bytes <= 0:
            raise SourceConfigError(f"{where}: token_target and max_text_bytes must be positive")
        files = tuple(s.get("files") or ())
        files_glob = s.get("files_glob")
        fmt = s.get("format")
        include = tuple(s.get("include") or ())
        if kind in HF_KINDS:
            if bool(files) == bool(files_glob):
                raise SourceConfigError(f"{where}: give exactly one of files / files_glob")
            if fmt not in FORMATS:
                raise SourceConfigError(f"{where}: format must be one of {sorted(FORMATS)}")
            if not s.get("text_field"):
                raise SourceConfigError(f"{where}: text_field required for hf_files")
        else:
            if not include:
                raise SourceConfigError(f"{where}: git sources need an include glob list")
        sources.append(
            Source(
                id=sid,
                bucket=bucket,
                kind=kind,
                repo=str(_req(s, "repo", where)),
                revision=revision,
                license=lic,
                license_note=str(s.get("license_note") or ""),
                token_target=token_target,
                max_text_bytes=max_bytes,
                files=files,
                files_glob=files_glob,
                format=fmt,
                text_field=s.get("text_field"),
                id_field=s.get("id_field"),
                title_field=s.get("title_field"),
                include=include,
                filter=_resolve_filter(s.get("filter"), named_filters, where),
            )
        )
    if not sources:
        raise SourceConfigError("no sources defined")
    return SourcesConfig(
        version=int(raw["version"]),
        raw_dir=str(raw["raw_dir"]),
        cache_dir=str(raw["cache_dir"]),
        bytes_per_token_estimate=int(raw.get("bytes_per_token_estimate", 4)),
        buckets=buckets,
        allowed_licenses=allowed,
        smoke=smoke,
        sources=tuple(sources),
        path=path,
        filters=named_filters,
        min_text_chars=int(raw.get("min_text_chars", 200)),
        max_file_bytes_code=int(raw.get("max_file_bytes_code", 1_000_000)),
    )


def load_sources(path: str | Path) -> SourcesConfig:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise SourceConfigError(f"{path}: top level must be a mapping")
    return parse_sources(raw, str(path))


def summary_lines(cfg: SourcesConfig) -> list[str]:
    lines = [f"{'id':<26}{'bucket':<17}{'kind':<10}{'license':<14}{'tokens':>8}  revision"]
    for s in cfg.sources:
        lines.append(
            f"{s.id:<26}{s.bucket:<17}{s.kind:<10}{s.license:<14}"
            f"{s.token_target / 1e6:>7.0f}M  {s.revision[:12]}"
        )
    lines.append("")
    total = 0
    for b, t in cfg.token_targets().items():
        total += t
        lines.append(f"  {b:<17}{t / 1e9:6.2f}B tokens target")
    lines.append(f"  {'total':<17}{total / 1e9:6.2f}B")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--validate", metavar="CONFIG", required=True)
    args = ap.parse_args(argv)
    try:
        cfg = load_sources(args.validate)
    except SourceConfigError as e:
        print(f"INVALID: {e}")
        return 1
    print("\n".join(summary_lines(cfg)))
    print(f"valid: {len(cfg.sources)} sources, {len(cfg.buckets)} buckets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
