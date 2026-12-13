"""The project tokenizer: byte-level BPE with per-digit splitting and fixed special tokens.

`build_tokenizer` creates the untrained pipeline (used by `train_bpe`); `ChemeTokenizer` loads a
saved one. Two rules make round-trips exact and keep data from forging control tokens:

* no normalizer and no decoder cleanup: ``decode(encode(x)) == x`` for every string;
* `encode` treats text that *looks like* a special token (``"<|endoftext|>"``) as ordinary
  bytes. Special tokens enter a sequence only by id (`special_id`, `eos_id`).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

from cheme_slm.contracts import EOS_TOKEN, PAD_TOKEN, SPECIAL_TOKENS, tokenizer_hash

TOKENIZER_FILE = "tokenizer.json"
META_FILE = "tokenizer_meta.json"


def build_tokenizer(pretokenize_regex: str) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pretokenize_regex), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    return tok


class TokenizerError(ValueError):
    pass


class ChemeTokenizer:
    def __init__(self, tok: Tokenizer, directory: Path | None = None):
        self._tok = tok
        self._tok.encode_special_tokens = True  # literal "<|eq|>" in text stays plain bytes
        self.directory = directory
        for i, t in enumerate(SPECIAL_TOKENS):
            got = tok.token_to_id(t)
            if got != i:
                raise TokenizerError(f"special token {t!r} has id {got}, expected {i}")

    @classmethod
    def load(cls, directory: str | Path) -> ChemeTokenizer:
        directory = Path(directory)
        path = directory / TOKENIZER_FILE
        if not path.exists():
            raise TokenizerError(f"{path}: missing")
        return cls(Tokenizer.from_file(str(path)), directory)

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size(with_added_tokens=True)

    @property
    def eos_id(self) -> int:
        return SPECIAL_TOKENS.index(EOS_TOKEN)

    @property
    def pad_id(self) -> int:
        return SPECIAL_TOKENS.index(PAD_TOKEN)

    def special_id(self, token: str) -> int:
        if token not in SPECIAL_TOKENS:
            raise TokenizerError(f"{token!r} is not a special token")
        return SPECIAL_TOKENS.index(token)

    def encode(self, text: str) -> list[int]:
        """Token ids for ordinary text; never emits a special-token id."""
        return self._tok.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        return [e.ids for e in self._tok.encode_batch(list(texts), add_special_tokens=False)]

    def decode(self, ids: Sequence[int]) -> str:
        """Exact inverse of `encode`; special-token ids decode to their literal text."""
        return self._tok.decode(list(ids), skip_special_tokens=False)

    def id_to_token(self, i: int) -> str | None:
        return self._tok.id_to_token(i)

    def vocab(self) -> dict[str, int]:
        return self._tok.get_vocab(with_added_tokens=True)

    def hash(self) -> str:
        if self.directory is None:
            raise TokenizerError("tokenizer was not loaded from a directory")
        return tokenizer_hash(self.directory)

    def meta(self) -> dict:
        if self.directory is None:
            return {}
        p = self.directory / META_FILE
        return json.loads(p.read_text()) if p.exists() else {}
