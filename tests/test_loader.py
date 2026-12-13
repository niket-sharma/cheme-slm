"""F3-04: EOS-packed shard loader with bucket mixing, phase switch and exact resume."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cheme_slm.contracts import (
    IGNORE_INDEX,
    MANIFEST_VERSION,
    SHARD_DTYPE,
    ShardInfo,
    ShardManifest,
    tokenizer_hash,
    validate_batch,
)
from cheme_slm.data import mixture
from cheme_slm.data.loader import ShardLoader

EOS = 0
SEQ = 16
MIX = {
    "ab": {"web": 0.7, "science": 0.3, "code": 0.0},
    "c": {"web": 0.2, "science": 0.5, "code": 0.3},
}


def _write_bucket(root: Path, bucket: str, split: str, base: int, docs_per_shard, n_shards):
    """Shard tokens encode (bucket, shard, doc, position) so tests can tell where a token came
    from: value = base + 1000*shard + 10*doc + pos (all < 65535), EOS ends each doc."""
    infos = []
    for sh in range(n_shards):
        toks, offs = [], [0]
        for d in range(docs_per_shard):
            length = 3 + (d * 7 + sh) % 9
            toks += [base + 1000 * sh + 10 * d + p for p in range(length)] + [EOS]
            offs.append(len(toks))
        rel = f"{bucket}/{split}/{bucket}_{split}_{sh:04d}"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        np.asarray(toks, dtype=np.uint16).tofile(root / f"{rel}.bin")
        np.asarray(offs, dtype=np.int64).tofile(root / f"{rel}.idx")
        from cheme_slm.data.shards import sha256_file

        infos.append(
            ShardInfo(f"{rel}.bin", bucket, split, len(toks), docs_per_shard,
                      sha256_file(root / f"{rel}.bin"))
        )  # fmt: skip
    return infos


@pytest.fixture
def shard_dir(tmp_path):
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / "tokenizer.json").write_text("{}")
    root = tmp_path / "shards"
    infos = (
        _write_bucket(root, "web", "train", 10000, 30, 3)
        + _write_bucket(root, "science", "train", 30000, 20, 2)
        + _write_bucket(root, "code", "train", 50000, 5, 1)
        + _write_bucket(root, "web", "val", 60000, 10, 1)
    )
    m = ShardManifest(MANIFEST_VERSION, tokenizer_hash(tok), SHARD_DTYPE, EOS, infos)
    (root / "manifest.json").write_text(json.dumps(m.to_dict()))
    return root, tok


def _loader(shard_dir, **kw):
    root, tok = shard_dir
    args = dict(shards_dir=root, tokenizer_dir=tok, split="train", seq_len=SEQ,
                micro_batch_size=4, mixture=MIX, seed=7, row_cursors=3)  # fmt: skip
    args.update(kw)
    return ShardLoader(**args)


def test_batch_contract_and_shift(shard_dir):
    ld = _loader(shard_dir)
    b = ld.next_batch("ab")
    validate_batch(b, SEQ)
    assert torch.equal(b["input_ids"][:, 1:], b["targets"][:, :-1])
    assert b["valid_mask"].all() and not (b["targets"] == IGNORE_INDEX).any()
    assert b["sample_ids"].tolist() == [0, 1, 2, 3]
    assert ld.consumed_valid_tokens == 4 * SEQ


def _bucket_of(row: torch.Tensor) -> str:
    v = int(row[row != EOS][0])
    return "web" if v < 30000 else "science" if v < 50000 else "code"


def test_rows_are_single_bucket_and_follow_their_cursor(shard_dir):
    ld = _loader(shard_dir)
    rows: dict[str, list] = {}
    for _ in range(30):
        b = ld.next_batch("ab")
        for x, y in zip(b["input_ids"], b["targets"], strict=True):
            bk = _bucket_of(x)
            assert all(_bucket_of(v.unsqueeze(0)) == bk for v in x[x != EOS])
            rows.setdefault(bk, []).append((x, y))
    for bk, rs in rows.items():
        c = ld.streams[bk].cursors
        assert c == 3
        in_pass = min(len(rs), ld.streams[bk].rows_per_pass)  # order restarts after a pass
        for j in range(in_pass - c):
            # the same cursor continues exactly where it stopped...
            assert int(rs[j + c][0][0]) == int(rs[j][1][-1])
        for j in range(min(len(rs) - 1, c - 1)):
            # ...while the next row of the bucket comes from a different segment
            assert int(rs[j + 1][0][0]) != int(rs[j][1][-1])


def test_each_token_is_a_target_once_per_pass(shard_dir):
    ld = _loader(shard_dir)
    s = ld.streams["web"]
    starts = sorted(s.row_pos(r) for r in range(s.rows_per_pass))
    assert starts == list(range(0, s.cursors * s.segment, SEQ))
    assert s.total - s.cursors * s.segment < s.cursors * SEQ + 1  # skipped tail is small
    assert all(s.pos_to_row(s.row_pos(r)) == r for r in range(s.rows_per_pass))


def test_eos_separates_documents(shard_dir):
    ld = _loader(
        shard_dir,
        mixture={"ab": {"web": 1.0, "science": 0.0, "code": 0.0}, "c": MIX["c"]},
        row_cursors=1,
    )
    x = torch.cat([ld.next_batch("ab")["input_ids"].flatten() for _ in range(5)])
    docs = [d for d in np.split(x.numpy(), np.where(x.numpy() == EOS)[0]) if len(d)]
    for d in docs[1:-1]:
        body = d[1:]  # drop the leading EOS
        assert np.all(np.diff(body) == 1), "a document's tokens are contiguous"


def test_mixture_and_phase_switch(shard_dir):
    ld = _loader(shard_dir, micro_batch_size=50)
    count = {"ab": {}, "c": {}}
    for phase in ("ab", "c"):
        for _ in range(40):
            for row in ld.next_batch(phase)["input_ids"]:
                bk = _bucket_of(row)
                count[phase][bk] = count[phase].get(bk, 0) + 1
    for phase in ("ab", "c"):
        n = sum(count[phase].values())
        for bk, w in MIX[phase].items():
            assert abs(count[phase].get(bk, 0) / n - w) < 0.03, (phase, bk, count)
    assert "code" not in count["ab"]  # zero weight is never drawn


def test_bucket_wraps_around(shard_dir):
    ld = _loader(
        shard_dir, mixture={"ab": {"web": 0.0, "science": 0.0, "code": 1.0}, "c": MIX["c"]}
    )
    total = ld.bucket_tokens("code")
    for _ in range(total // (4 * SEQ) + 3):
        ld.next_batch("ab")
    assert ld.passes("code") > 1.0


def test_resume_is_exact(shard_dir):
    def run(ld, n, phases):
        return [ld.next_batch(phases[i]) for i in range(n)]

    phases = ["ab"] * 9 + ["c"] * 9
    straight = run(_loader(shard_dir), 18, phases)
    a = _loader(shard_dir)
    first = run(a, 9, phases)
    state = json.loads(json.dumps(a.state_dict()))  # must survive serialization
    assert state["phase"] == "ab" and set(state["positions"]) == {"web", "science", "code"}
    b = _loader(shard_dir)
    b.load_state_dict(state)
    second = run(b, 9, phases[9:])
    for x, y in zip(straight, first + second, strict=True):
        for k in x:
            assert torch.equal(x[k], y[k]), k
    assert b.consumed_valid_tokens == 18 * 4 * SEQ


def test_tokenizer_mismatch_fails(shard_dir):
    root, tok = shard_dir
    (tok / "tokenizer.json").write_text('{"changed": true}')
    with pytest.raises(ValueError, match="tokenizer hash mismatch"):
        _loader(shard_dir)


def test_missing_bucket_or_bad_shard_fails(shard_dir):
    with pytest.raises(ValueError, match="no train shards"):
        _loader(shard_dir, mixture={"ab": {"math": 1.0}, "c": {"math": 1.0}})
    root, _ = shard_dir
    (root / "code/train/code_train_0000.bin").write_bytes(b"\x00\x00")
    with pytest.raises(ValueError, match="size"):
        _loader(shard_dir)


def test_eval_rows_cover_val_split_without_wrapping(shard_dir):
    ld = _loader(shard_dir, split="val", mixture={"ab": {"web": 1.0}, "c": {"web": 1.0}})
    rows = list(ld.eval_batches("web", micro_batch_size=3))
    n_tokens = ld.bucket_tokens("web")
    assert sum(int(b["valid_mask"].sum()) for b in rows) == (n_tokens - 1) // SEQ * SEQ
    for b in rows:
        validate_batch(b, SEQ)


def test_exposure_report():
    tokens = {"web": 1000, "code": 10}
    mix = {"ab": {"web": 0.9, "code": 0.1}, "c": {"web": 0.5, "code": 0.5}}
    rep = mixture.expected_passes(tokens, mix, decay_start_tokens=800, total_tokens=1000)
    # code: 0.1*800 + 0.5*200 = 180 tokens over 10 unique → 18 passes
    assert rep["code"] == pytest.approx(18.0)
    assert rep["web"] == pytest.approx((0.9 * 800 + 0.5 * 200) / 1000)
