"""Exact deduplication on normalized text (F3-02).

Two documents are duplicates when they are equal after lower-casing and collapsing all
whitespace. Fetch-time normalization (`normalize.normalize_text`: NFC, newlines, control
characters) has already been applied to every record. Near-duplicate clustering (v1.1 P4-02) is
out of scope; see fast plan §7.
"""

from __future__ import annotations

import hashlib


def normalize_for_dedup(text: str) -> str:
    return " ".join(text.lower().split())


def dedup_key(text: str) -> bytes:
    """16-byte BLAKE2b digest of the normalized text."""
    return hashlib.blake2b(normalize_for_dedup(text).encode("utf-8"), digest_size=16).digest()


class Deduper:
    """Remembers the first document seen for each normalized text."""

    def __init__(self) -> None:
        self._first: dict[bytes, str] = {}

    def add(self, text: str, ident: str) -> str | None:
        """Record ``text``; return the id of an earlier identical document, or None if new."""
        return self.add_normalized(normalize_for_dedup(text), ident)

    def add_normalized(self, norm: str, ident: str) -> str | None:
        """As `add`, for text already passed through `normalize_for_dedup`."""
        key = hashlib.blake2b(norm.encode("utf-8"), digest_size=16).digest()
        prior = self._first.get(key)
        if prior is None:
            self._first[key] = ident
        return prior

    def __len__(self) -> int:
        return len(self._first)
