"""Text normalization for raw snapshots (F3-01).

Conservative on purpose: it fixes encoding and whitespace artefacts and nothing else, so
equations, signs, exponents, subscripts, units and tables survive untouched.
"""

from __future__ import annotations

import re
import unicodedata

# Control characters except \n and \t. \r is handled separately (CRLF -> LF).
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u0080-\u009f﻿​]")
_TRAILING_WS = re.compile(r"[ \t]+\n")
_MANY_BLANK = re.compile(r"\n{3,}")
# Non-breaking and other exotic spaces -> ordinary space (keeps column alignment semantics).
_SPACES = re.compile(r"[  -   　]")


def normalize_text(text: str) -> str:
    """NFC, LF newlines, no control chars, no trailing spaces, at most two consecutive newlines."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = _SPACES.sub(" ", text)
    text = _TRAILING_WS.sub("\n", text)
    text = _MANY_BLANK.sub("\n\n", text)
    return text.strip("\n").rstrip(" \t")


def keyword_hits(text: str, keywords: list[str]) -> int:
    """Number of *distinct* keywords that occur in the text (case-insensitive substring)."""
    low = text.lower()
    return sum(1 for k in keywords if k.lower() in low)
