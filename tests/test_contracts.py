import numpy as np
import pytest

from cheme_slm.contracts import (
    IGNORE_INDEX,
    LOADER_STATE_VERSION,
    MANIFEST_VERSION,
    N_RESERVED,
    SPECIAL_TOKENS,
    LoaderState,
    ShardInfo,
    ShardManifest,
    tokenizer_hash,
    validate_batch,
)


def _batch(b=2, t=8):
    ids = np.zeros((b, t), dtype=np.int64)
    tg = np.ones((b, t), dtype=np.int64)
    tg[0, -1] = IGNORE_INDEX
    return {
        "input_ids": ids,
        "targets": tg,
        "valid_mask": tg != IGNORE_INDEX,
        "sample_ids": np.arange(b, dtype=np.int64),
    }


def test_valid_batch_passes():
    validate_batch(_batch(), seq_len=8)


def test_batch_missing_key():
    b = _batch()
    del b["sample_ids"]
    with pytest.raises(ValueError, match="missing"):
        validate_batch(b, 8)


def test_batch_wrong_shape():
    with pytest.raises(ValueError, match="shape"):
        validate_batch(_batch(t=8), seq_len=16)


def test_batch_wrong_dtype():
    b = _batch()
    b["input_ids"] = b["input_ids"].astype(np.int32)
    with pytest.raises(ValueError, match="dtype"):
        validate_batch(b, 8)


def test_batch_mask_inconsistent():
    b = _batch()
    b["valid_mask"][:] = True
    with pytest.raises(ValueError, match="valid_mask"):
        validate_batch(b, 8)


def test_batch_with_torch_tensors():
    torch = pytest.importorskip("torch")
    b = {k: torch.from_numpy(v) for k, v in _batch().items()}
    validate_batch(b, 8)


def test_loader_state_roundtrip():
    st = LoaderState(
        version=LOADER_STATE_VERSION,
        phase="ab",
        consumed_valid_tokens=10,
        next_sample_id=3,
        positions={"web": {"shard": 0, "doc": 5, "token": 17}},
        rng_state=[1, 2, 3],
    )
    assert LoaderState.from_dict(st.to_dict()) == st
    with pytest.raises(ValueError, match="version"):
        LoaderState.from_dict({**st.to_dict(), "version": 99})


def test_manifest_roundtrip_and_hash_check():
    m = ShardManifest(
        version=MANIFEST_VERSION,
        tokenizer_hash="a" * 64,
        dtype="uint16",
        eos_id=0,
        shards=[ShardInfo("train/web_000.bin", "web", "train", 100, 3, "b" * 64)],
    )
    m2 = ShardManifest.from_dict(m.to_dict())
    assert m2 == m
    m2.check_tokenizer("a" * 64)
    with pytest.raises(ValueError, match="mismatch"):
        m2.check_tokenizer("c" * 64)


def test_tokenizer_hash_is_content_and_name_sensitive(tmp_path):
    (tmp_path / "tokenizer.json").write_text("{}")
    h1 = tokenizer_hash(tmp_path)
    (tmp_path / "tokenizer.json").write_text("{ }")
    h2 = tokenizer_hash(tmp_path)
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "extra.txt").write_text("")
    h3 = tokenizer_hash(tmp_path)
    assert len({h1, h2, h3}) == 3 and len(h1) == 64


def test_special_tokens_unique_and_reserved():
    assert len(set(SPECIAL_TOKENS)) == len(SPECIAL_TOKENS)
    assert sum(t.startswith("<|reserved_") for t in SPECIAL_TOKENS) == N_RESERVED
    assert all(t.startswith("<|") and t.endswith("|>") for t in SPECIAL_TOKENS)
