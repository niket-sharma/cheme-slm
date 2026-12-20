"""F4-02: periodic held-out eval in training, the unigram baseline, and the `model` gate."""

import json
import math

import numpy as np
import pytest
import torch

from cheme_slm.config import load_config
from cheme_slm.tools.release_gate import check_finite_metrics
from cheme_slm.tools.release_gate import main as gate_main
from cheme_slm.train import checkpoint as ckpt
from cheme_slm.train.cli import main as cli_main
from cheme_slm.train.evaluate import unigram_ce
from tests.test_evaluate import BUCKETS, _tiny_with, _val, data  # noqa: F401


def test_unigram_ce_is_the_empirical_entropy_of_the_scored_targets(data, tmp_path):  # noqa: F811
    cfg = load_config(_tiny_with(data, tmp_path))
    val = _val(cfg)
    out = unigram_ce(val, rows_per_bucket=6, micro_batch_size=4, vocab_size=cfg.model.vocab_size)
    assert set(out) == set(BUCKETS)
    for b in BUCKETS:
        tg = torch.cat([x["targets"].flatten() for x in val.eval_batches(b, 4, max_rows=6)])
        counts = np.bincount(tg.numpy(), minlength=cfg.model.vocab_size).astype(np.float64)
        p = counts[counts > 0] / counts.sum()
        assert out[b]["tokens"] == tg.numel()
        assert out[b]["ce"] == pytest.approx(float(-(p * np.log(p)).sum()), rel=1e-12)


def test_check_finite_metrics(tmp_path):
    p = tmp_path / "metrics.jsonl"
    p.write_text(json.dumps({"ce": 3.0, "z_loss": 1.0, "grad_norm": 0.5}) + "\n")
    assert check_finite_metrics(p) == (True, 1)
    with open(p, "a") as fh:
        fh.write('{"ce": NaN, "z_loss": 1.0, "grad_norm": 0.5}\n')
    assert check_finite_metrics(p) == (False, 2)
    assert check_finite_metrics(tmp_path / "missing.jsonl") == (False, 0)


def _train_tiny(data, tmp_path):  # noqa: F811
    cfg_path = _tiny_with(data, tmp_path)
    run = tmp_path / "run"
    assert cli_main(["--config", str(cfg_path), "--run-dir", str(run), "--device", "cpu"]) == 0
    return cfg_path, run


def test_training_writes_periodic_eval_fingerprint_and_provenance(data, tmp_path):  # noqa: F811
    cfg_path, run = _train_tiny(data, tmp_path)
    cfg = load_config(cfg_path)
    evals = [json.loads(x) for x in (run / "eval.jsonl").read_text().splitlines()]
    toks = [e["consumed_valid_tokens"] for e in evals]
    # one eval per crossed interval plus the final one, never two at the same token count
    assert toks == sorted(set(toks)) and toks[-1] >= cfg.schedule.total_tokens
    assert len(evals) >= cfg.schedule.total_tokens // cfg.run.eval_interval_tokens
    assert all(set(e["buckets"]) == set(BUCKETS) and math.isfinite(e["weighted_ce"]) for e in evals)
    fp = torch.load(run / "final_logits.pt", weights_only=False)
    assert fp["checkpoint"] == (run / "latest").read_text().strip()
    prov = ckpt.load(ckpt.latest_path(run))["provenance"]
    for k in ("config_sha256", "tokenizer_sha256", "shards_manifest_sha256"):
        assert isinstance(prov[k], str) and len(prov[k]) == 64


def test_eval_schedule_survives_resume(data, tmp_path):  # noqa: F811
    cfg_path = _tiny_with(data, tmp_path)
    run = tmp_path / "run"
    args = ["--config", str(cfg_path), "--run-dir", str(run), "--device", "cpu"]
    assert cli_main([*args, "--max-updates", "20"]) == 0
    assert cli_main([*args, "--resume"]) == 0
    toks = [json.loads(x)["consumed_valid_tokens"]
            for x in (run / "eval.jsonl").read_text().splitlines()]  # fmt: skip
    assert toks == sorted(set(toks))


def test_model_gate_passes_on_a_trained_run_and_reports(data, tmp_path):  # noqa: F811
    _, run = _train_tiny(data, tmp_path)
    out = tmp_path / "t1.md"
    rc = gate_main(["--stage", "model", "--run-dir", str(run), "--out", str(out),
                    "--device", "cpu", "--tokenizer", "none"])  # fmt: skip
    text = out.read_text()
    res = json.loads((run / "gate_model.json").read_text())
    checks = {c["name"]: c["ok"] for c in res["checks"]}
    assert checks["loss finite"] and checks["reload logits match"] and checks["provenance"]
    assert checks["per-bucket CE reported"]
    # random-token data: a tiny model cannot beat the val set's own unigram entropy, so the gate
    # must report that honestly and fail
    assert rc == (0 if all(checks.values()) else 1)
    assert "unigram" in text and all(b in text for b in BUCKETS)


def test_model_gate_fails_on_tampered_weights(data, tmp_path):  # noqa: F811
    _, run = _train_tiny(data, tmp_path)
    path = ckpt.latest_path(run)
    state = ckpt.load(path)
    state["model"]["embed.weight"] += 0.01
    torch.save(state, path)
    rc = gate_main(["--stage", "model", "--run-dir", str(run), "--out", str(tmp_path / "r.md"),
                    "--device", "cpu", "--tokenizer", "none"])  # fmt: skip
    checks = {
        c["name"]: c["ok"] for c in json.loads((run / "gate_model.json").read_text())["checks"]
    }
    assert rc == 1 and not checks["reload logits match"]


# --- gate `scale` (F8-01) ------------------------------------------------------------------------


def _ho(**ce):
    return {b: {"ce": v, "tokens": 1000} for b, v in ce.items()}


def test_scale_check_requires_every_bucket_below_t1():
    from cheme_slm.tools.release_gate import scale_check

    t1 = _ho(web=3.4, code=2.6)
    assert scale_check(_ho(web=3.1, code=2.4), t1, 2000, 2000)["ok"]
    bad = scale_check(_ho(web=3.1, code=2.7), t1, 2000, 2000)
    assert not bad["ok"] and "code" in bad["detail"]
    assert not scale_check(_ho(web=3.1), t1, 2000, 1000)["ok"]  # missing bucket
    assert not scale_check(_ho(web=3.1, code=2.6), t1, 2000, 2000)["ok"]  # equal is not below


def test_scale_check_needs_identical_rows():
    from cheme_slm.tools.release_gate import scale_check

    t1 = _ho(web=3.4)
    t2 = {"web": {"ce": 3.0, "tokens": 999}}
    r = scale_check(t2, t1, 1000, 999)
    assert not r["ok"] and "rows differ" in r["detail"]
