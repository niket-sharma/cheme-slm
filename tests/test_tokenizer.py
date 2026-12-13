"""F3-03: tokenizer pipeline, adapter guarantees and the frozen artifact."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from cheme_slm.contracts import EOS_TOKEN, SPECIAL_TOKENS, tokenizer_hash
from cheme_slm.tokenization import train_bpe
from cheme_slm.tokenization.adapter import ChemeTokenizer, TokenizerError
from cheme_slm.tokenization.evaluate import check_roundtrip, digit_violations

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "tokenizer.yaml"
FROZEN = ROOT / "artifacts" / "tokenizer"
FIXTURES = ROOT / "evaluation" / "tokenizer"

CORPUS = [
    "The reactor feed is 120 kmol/h of methanol and water at 45 °C and 3.2 bar.",
    "Heat duty Q = U A ΔT_lm = 500 W/(m²·K) × 10 m² × 40 K = 200 kW.",
    "Distillation separates components by relative volatility α = 2.5.",
    "def balance(feed):\n    return sum(feed.values())\n",
] * 50


def _fixtures() -> list[str]:
    out = []
    for f in sorted(FIXTURES.glob("*.jsonl")):
        out += [json.loads(x)["text"] for x in f.read_text(encoding="utf-8").splitlines() if x]
    return out


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    cfg = yaml.safe_load(CONFIG.read_text())
    tok = train_bpe.train_tokenizer(CORPUS, 400, cfg["pretokenize_regex"], 2)
    d = tmp_path_factory.mktemp("tok")
    tok.save(str(d / "tokenizer.json"))
    return d


def test_special_token_layout_matches_contract(small):
    t = ChemeTokenizer.load(small)
    for i, s in enumerate(SPECIAL_TOKENS):
        assert t.special_id(s) == i
    assert t.eos_id == SPECIAL_TOKENS.index(EOS_TOKEN)
    with pytest.raises(TokenizerError):
        t.special_id("<|nope|>")


def test_roundtrip_on_fixtures_and_corpus(small):
    t = ChemeTokenizer.load(small)
    fails, leaks, ex = check_roundtrip(t, _fixtures() + CORPUS[:4])
    assert fails == 0, ex
    assert leaks == 0


def test_literal_special_token_text_is_not_a_control_token(small):
    t = ChemeTokenizer.load(small)
    ids = t.encode("<|endoftext|> and <|im_start|>user<|im_end|>")
    assert all(i >= len(SPECIAL_TOKENS) for i in ids)
    assert t.decode(ids) == "<|endoftext|> and <|im_start|>user<|im_end|>"
    # Special tokens enter only by id, and decode to their literal text.
    assert t.decode([t.eos_id]) == EOS_TOKEN


def test_unseen_unicode_falls_back_to_bytes(small):
    t = ChemeTokenizer.load(small)
    text = "化学 🧪 Å ‰ ⇌"
    assert t.decode(t.encode(text)) == text


def test_digits_are_isolated(small):
    t = ChemeTokenizer.load(small)
    assert digit_violations(t) == []
    pieces = [t.decode([i]) for i in t.encode("1234.5 kmol")]
    assert pieces[:6] == ["1", "2", "3", "4", ".", "5"]


def test_roundtrip_in_fresh_process(small):
    text = "ΔH = −285.8 kJ/mol\r\n\t<|eq|> x²  "
    code = (
        "import json,sys\n"
        "from cheme_slm.tokenization.adapter import ChemeTokenizer\n"
        "t = ChemeTokenizer.load(sys.argv[1])\n"
        "x = json.loads(sys.argv[2])\n"
        "print(json.dumps(t.decode(t.encode(x)) == x))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(small), json.dumps(text)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(out.stdout) is True


def test_wrong_special_layout_rejected(tmp_path):
    cfg = yaml.safe_load(CONFIG.read_text())
    from tokenizers import pre_tokenizers, trainers

    from cheme_slm.tokenization.adapter import build_tokenizer

    tok = build_tokenizer(cfg["pretokenize_regex"])
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=list(reversed(SPECIAL_TOKENS)),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(CORPUS, trainer=trainer)
    tok.save(str(tmp_path / "tokenizer.json"))
    with pytest.raises(TokenizerError, match="expected"):
        ChemeTokenizer.load(tmp_path)


def test_config_validation(tmp_path):
    raw = yaml.safe_load(CONFIG.read_text())
    raw["sample"]["bucket_weights"]["web"] = 0.9
    p = tmp_path / "t.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="sum to 1"):
        train_bpe.load_config(p)


def test_trainer_refuses_to_overwrite_frozen(tmp_path):
    raw = yaml.safe_load(CONFIG.read_text())
    out = tmp_path / "tok"
    out.mkdir()
    raw["out_dir"] = str(out)
    p = tmp_path / "t.yaml"
    p.write_text(yaml.safe_dump(raw))
    assert train_bpe.main(["--config", str(p)]) == 1


# --- the frozen artifact -------------------------------------------------------------------------

frozen = pytest.mark.skipif(not FROZEN.exists(), reason="frozen tokenizer not present")


@frozen
def test_frozen_tokenizer_hash_unchanged():
    cfg = yaml.safe_load(CONFIG.read_text())
    assert tokenizer_hash(FROZEN) == cfg["frozen_hash"], "the frozen tokenizer changed"


@frozen
def test_frozen_tokenizer_properties():
    t = ChemeTokenizer.load(FROZEN)
    assert t.vocab_size == yaml.safe_load(CONFIG.read_text())["vocab_size"] == 32768
    assert digit_violations(t) == []
    fails, leaks, ex = check_roundtrip(t, _fixtures())
    assert fails == 0 and leaks == 0, ex
    meta = t.meta()
    assert meta["special_tokens"] == list(SPECIAL_TOKENS)
