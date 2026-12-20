"""F4-01: held-out per-bucket CE, the shard loader in the train CLI, and the LR sweep."""

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch.nn import functional as F

from cheme_slm.config import ConfigError, load_config
from cheme_slm.contracts import (
    MANIFEST_VERSION,
    SHARD_DTYPE,
    ShardInfo,
    ShardManifest,
    tokenizer_hash,
)
from cheme_slm.data.loader import ShardLoader
from cheme_slm.data.shards import sha256_file
from cheme_slm.model import Decoder
from cheme_slm.train import checkpoint as ckpt
from cheme_slm.train.cli import main as cli_main
from cheme_slm.train.evaluate import evaluate_buckets, weighted_ce

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CPU = torch.device("cpu")
BUCKETS = ("web", "science", "cheme_reference", "code", "math")
EOS = 0


def _write(root: Path, bucket: str, split: str, n_docs: int, rng: np.random.Generator):
    toks, offs = [], [0]
    for _ in range(n_docs):
        toks += rng.integers(1, 512, size=int(rng.integers(5, 40))).tolist() + [EOS]
        offs.append(len(toks))
    rel = f"{bucket}/{split}/{bucket}_{split}_0000"
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    np.asarray(toks, dtype=np.uint16).tofile(root / f"{rel}.bin")
    np.asarray(offs, dtype=np.int64).tofile(root / f"{rel}.idx")
    return ShardInfo(
        f"{rel}.bin", bucket, split, len(toks), n_docs, sha256_file(root / f"{rel}.bin")
    )


@pytest.fixture
def data(tmp_path):
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / "tokenizer.json").write_text("{}")
    root = tmp_path / "shards"
    rng = np.random.default_rng(0)
    infos = [_write(root, b, s, 200 if s == "train" else 40, rng)
             for b in BUCKETS for s in ("train", "val")]  # fmt: skip
    m = ShardManifest(MANIFEST_VERSION, tokenizer_hash(tok), SHARD_DTYPE, EOS, infos)
    (root / "manifest.json").write_text(json.dumps(m.to_dict()))
    return root, tok


def _tiny_with(data, tmp_path: Path, **sections) -> Path:
    raw = yaml.safe_load((CONFIGS / "tiny.yaml").read_text())
    raw["data"]["shards_dir"], raw["data"]["tokenizer_dir"] = str(data[0]), str(data[1])
    raw["eval"] = {"rows_per_bucket": 6, "micro_batch_size": 4}
    raw.update(sections)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _val(cfg):
    d = cfg.data
    return ShardLoader(d.shards_dir, d.tokenizer_dir, "val", cfg.batch.seq_len, 4, d.mixture,
                       cfg.run.seed, d.row_cursors)  # fmt: skip


# --- evaluation ----------------------------------------------------------------------------------


def test_bucket_ce_matches_full_logits_cross_entropy(data, tmp_path):
    cfg = load_config(_tiny_with(data, tmp_path))
    torch.manual_seed(0)
    model = Decoder(cfg.model).train()
    val = _val(cfg)
    out = evaluate_buckets(model, val, rows_per_bucket=6, micro_batch_size=4, device=CPU)
    assert model.training, "evaluation must restore train mode"
    assert set(out) == set(BUCKETS)
    model.eval()
    with torch.no_grad():
        for b in BUCKETS:
            rows = list(val.eval_batches(b, 6, max_rows=6))
            assert len(rows) == 1
            logits, _ = model(rows[0]["input_ids"])
            ref = F.cross_entropy(logits.float().flatten(0, 1), rows[0]["targets"].flatten())
            assert out[b]["tokens"] == 6 * cfg.batch.seq_len
            assert out[b]["ce"] == pytest.approx(float(ref), rel=1e-5)


def test_bucket_ce_is_repeatable_and_chunk_invariant(data, tmp_path):
    cfg = load_config(_tiny_with(data, tmp_path))
    torch.manual_seed(0)
    model = Decoder(cfg.model)
    val = _val(cfg)
    a = evaluate_buckets(model, val, 6, 4, CPU)
    b = evaluate_buckets(model, val, 6, 4, CPU)
    c = evaluate_buckets(model, val, 6, 3, CPU, chunk_size=32)
    for k in BUCKETS:
        assert a[k] == b[k]
        assert c[k]["tokens"] == a[k]["tokens"]
        assert c[k]["ce"] == pytest.approx(a[k]["ce"], rel=1e-5)


def test_weighted_ce_ignores_zero_weights():
    per = {"a": {"ce": 2.0}, "b": {"ce": 4.0}, "c": {"ce": 100.0}}
    assert weighted_ce(per, {"a": 0.25, "b": 0.75, "c": 0.0}) == pytest.approx(3.5)


# --- config ---------------------------------------------------------------------------------------


def test_sweep_requires_eval_section(data, tmp_path):
    path = _tiny_with(
        data, tmp_path, sweep={"peak_lrs": [1e-3, 2e-3], "run_dir": "x", "report": "y"}
    )
    raw = yaml.safe_load(path.read_text())
    del raw["eval"]
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="eval"):
        load_config(path)


def test_lr_probe_config_matches_t1_except_schedule_and_budget():
    t1, probe = load_config(CONFIGS / "t1_50m.yaml"), load_config(CONFIGS / "lr_probe.yaml")
    assert probe.model == t1.model and probe.optim == t1.optim and probe.data == t1.data
    assert probe.batch == t1.batch and probe.eval == t1.eval
    assert probe.sweep is not None and t1.schedule.peak_lr in probe.sweep.peak_lrs
    assert probe.run.budget == "lr_probe"
    assert probe.schedule.min_lr / probe.schedule.peak_lr == pytest.approx(
        t1.schedule.min_lr / t1.schedule.peak_lr
    )


# --- CLI ------------------------------------------------------------------------------------------


def test_cli_train_on_shards_and_resume(data, tmp_path):
    cfg_path = _tiny_with(data, tmp_path)
    args = ["--config", str(cfg_path), "--run-dir", str(tmp_path / "run"), "--device", "cpu"]
    assert cli_main([*args, "--max-updates", "2"]) == 0
    assert cli_main([*args, "--max-updates", "3", "--resume"]) == 0
    state = ckpt.load(ckpt.latest_path(tmp_path / "run"))
    assert state["updates"] == 3
    assert state["loader_state"]["next_sample_id"] > 0


def test_cli_sweep_ranks_by_heldout_ce_and_skips_finished_runs(data, tmp_path):
    sweep = {"peak_lrs": [1e-4, 3e-3], "run_dir": str(tmp_path / "sweep"),
             "report": str(tmp_path / "lr_probe.md")}  # fmt: skip
    cfg_path = _tiny_with(data, tmp_path, sweep=sweep)
    args = ["--config", str(cfg_path), "--mode", "sweep", "--device", "cpu"]
    assert cli_main(args) == 0
    res = json.loads((tmp_path / "sweep" / "sweep.json").read_text())
    assert [r["peak_lr"] for r in res["runs"]] == [1e-4, 3e-3]
    for r in res["runs"]:
        assert math.isfinite(r["weighted_ce"]) and set(r["buckets"]) == set(BUCKETS)
        assert r["consumed_valid_tokens"] >= load_config(cfg_path).schedule.total_tokens
    best = min(res["runs"], key=lambda r: r["weighted_ce"])
    assert res["chosen_peak_lr"] == best["peak_lr"]
    report = (tmp_path / "lr_probe.md").read_text()
    assert "Chosen peak LR" in report and f"{best['peak_lr']:g}" in report

    # Re-running reuses finished runs instead of training them again.
    stamps = {p: p.stat().st_mtime_ns for p in (tmp_path / "sweep").glob("*/eval.json")}
    assert len(stamps) == 2
    assert cli_main(args) == 0
    assert {p: p.stat().st_mtime_ns for p in stamps} == stamps


def test_sweep_lr_scaling_keeps_min_lr_ratio(data, tmp_path):
    from cheme_slm.train.cli import config_for_lr

    cfg = load_config(_tiny_with(data, tmp_path))
    c = config_for_lr(cfg, 6e-3)
    assert c.schedule.peak_lr == 6e-3
    assert c.schedule.min_lr == pytest.approx(6e-3 * cfg.schedule.min_lr / cfg.schedule.peak_lr)
    assert dataclasses.replace(c, schedule=cfg.schedule) == cfg


def test_lr_probe_t2_config_matches_t2_except_schedule_and_budget():
    t2, probe = load_config(CONFIGS / "t2_151m.yaml"), load_config(CONFIGS / "lr_probe_t2.yaml")
    assert probe.model == t2.model and probe.optim == t2.optim and probe.data == t2.data
    assert probe.batch == t2.batch and probe.eval == t2.eval
    assert probe.sweep is not None and t2.schedule.peak_lr in probe.sweep.peak_lrs
    assert probe.run.budget == "lr_probe_t2" and t2.run.budget == "t2"
    assert probe.schedule.min_lr / probe.schedule.peak_lr == pytest.approx(
        t2.schedule.min_lr / t2.schedule.peak_lr
    )
