"""Benchmark contamination check (F3-02).

A training document is contaminated when its normalized text contains, as a substring, the
normalized text of a benchmark question, a long answer string or a long string input (such as
a stream record). Strings shorter than ``min_chars`` are skipped: an answer like "40 kg/h" would
match unrelated documents. Matching is exact after `normalize_for_dedup`; paraphrases are not
caught (fast plan §7 records this limit).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from cheme_slm.data.dedup import normalize_for_dedup
from cheme_slm.data.normalize import normalize_text
from cheme_slm.evaluation.schema import NumericAnswer
from cheme_slm.evaluation.validate import load_suite


def _norm(text: str) -> str:
    return normalize_for_dedup(normalize_text(text))


def benchmark_patterns(suite: Path, min_chars: int) -> list[str]:
    """Normalized strings from every dev and test item that are at least ``min_chars`` long."""
    out: set[str] = set()
    for items in load_suite(Path(suite)).values():
        for it in items:
            cands = [it.question]
            if isinstance(it.answer, NumericAnswer):
                cands.append(f"{it.answer.value:g} {it.answer.unit}")
            cands += [v for v in it.inputs.values() if isinstance(v, str)]
            for c in cands:
                n = _norm(c)
                if len(n) >= min_chars:
                    out.add(n)
    return sorted(out)


class Decontaminator:
    def __init__(self, patterns: Iterable[str]):
        self.patterns = tuple(patterns)

    def match(self, text: str) -> bool:
        """True if the document contains any pattern. ``text`` is normalized here."""
        return self.match_normalized(normalize_for_dedup(text))

    def match_normalized(self, norm: str) -> bool:
        return any(p in norm for p in self.patterns)
