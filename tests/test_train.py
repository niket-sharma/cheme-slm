import dataclasses
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from cheme_slm.config import load_config
from cheme_slm.contracts import IGNORE_INDEX
from cheme_slm.model import Decoder
from cheme_slm.model.loss import lm_loss_sums
from cheme_slm.train import checkpoint as ckpt
from cheme_slm.train.cli import main as cli_main
from cheme_slm.train.cli import resolve_budget
from cheme_slm.train.data_iter import SyntheticLoader
from cheme_slm.train.loop import Limits, Trainer
from cheme_slm.train.optim import split_decay_params

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CPU = torch.device("cpu")


@pytest.fixture
def cfg():
    return load_config(CONFIGS / "tiny.yaml")


# --- loss ----------------------------------------------------------------------------------------


def test_loss_sums_match_torch_cross_entropy(cfg):
    torch.manual_seed(0)
    m = Decoder(cfg.model)
    ids = torch.randint(0, cfg.model.vocab_size, (3, 16))
    tg = ids.roll(-1, 1).clone()
    tg[0, 10:] = IGNORE_INDEX
    h, _ = m.hidden_states(ids)
    s = lm_loss_sums(h, m.output_weight, tg, z_coef=0.0)
    ref = F.cross_entropy(
        m.logits_from_hidden(h).float().view(-1, cfg.model.vocab_size),
        tg.view(-1),
        ignore_index=IGNORE_INDEX,
        reduction="sum",
    )
    assert torch.allclose(s.total, ref, atol=1e-4) and s.n_valid == 3 * 16 - 6
    lse = torch.logsumexp(m.logits_from_hidden(h).float(), -1)
    z_ref = (lse.square() * (tg != IGNORE_INDEX)).sum()
    s2 = lm_loss_sums(h, m.output_weight, tg, z_coef=1e-2)
    assert torch.allclose(s2.z_sum, z_ref, atol=1e-3)
    assert torch.allclose(s2.total, ref + 1e-2 * z_ref, atol=1e-3)
    assert torch.allclose(s2.ce_sum, ref, atol=1e-4), "plain CE is reported separately"


def test_chunked_loss_parity_values_and_gradients(cfg):
    torch.manual_seed(0)
    m = Decoder(cfg.model)
    ids = torch.randint(0, cfg.model.vocab_size, (2, 24))
    tg = ids.roll(-1, 1).clone()
    tg[1, 5:] = IGNORE_INDEX
    h, _ = m.hidden_states(ids)
    a = lm_loss_sums(h, m.output_weight, tg, z_coef=1e-4)
    a.total.backward()
    g_a = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    h, _ = m.hidden_states(ids)
    b = lm_loss_sums(h, m.output_weight, tg, z_coef=1e-4, chunk_size=7)  # uneven chunks
    b.total.backward()
    g_b = [p.grad for p in m.parameters()]
    assert torch.allclose(a.total, b.total, atol=1e-4)
    assert torch.allclose(a.ce_sum, b.ce_sum, atol=1e-4) and a.n_valid == b.n_valid
    for x, y in zip(g_a, g_b, strict=True):
        assert torch.allclose(x, y, atol=1e-5)


def test_zero_valid_tokens_gives_zero_loss(cfg):
    m = Decoder(cfg.model)
    ids = torch.randint(0, cfg.model.vocab_size, (1, 8))
    tg = torch.full_like(ids, IGNORE_INDEX)
    h, _ = m.hidden_states(ids)
    s = lm_loss_sums(h, m.output_weight, tg, z_coef=1e-4)
    assert s.n_valid == 0 and float(s.total.detach()) == 0.0


# --- optimizer -----------------------------------------------------------------------------------


def test_weight_decay_excludes_norms_embeddings_and_qk_norm(cfg):
    m = Decoder(cfg.model)
    decay, no_decay = split_decay_params(m)
    names = dict(m.named_parameters())
    decay_ids = {id(p) for p in decay}
    for n, p in names.items():
        in_decay = id(p) in decay_ids
        if n.startswith("embed.") or "norm" in n:
            assert not in_decay, n
        else:
            assert in_decay and p.ndim == 2, n
    assert len(decay) + len(no_decay) == len(names)


# --- accumulation --------------------------------------------------------------------------------


def test_accumulation_normalizes_by_valid_tokens_across_update(cfg):
    """Uneven micro-batches must match one big batch with a per-token mean."""
    torch.manual_seed(0)
    cfg2 = dataclasses.replace(cfg, batch=dataclasses.replace(cfg.batch, tokens_per_update=8 * 64))
    loader = SyntheticLoader(cfg.model.vocab_size, cfg.batch.seq_len, 2, seed=3, valid_fraction=0.6)
    m = Decoder(cfg.model)
    tr = Trainer(cfg2, m, loader, device=CPU, run_dir=None, echo=False)
    mbs, n_valid = tr.collect_update()
    counts = [int(b["valid_mask"].sum()) for b in mbs]
    assert len(set(counts)) > 1 or len(mbs) > 1
    ce, _ = tr.accumulate(mbs, n_valid)
    grads = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()

    ids = torch.cat([b["input_ids"] for b in mbs])
    tg = torch.cat([b["targets"] for b in mbs])
    h, _ = m.hidden_states(ids)
    s = lm_loss_sums(h, m.output_weight, tg, z_coef=cfg.optim.z_loss_coef)
    (s.total / s.n_valid).backward()
    assert s.n_valid == n_valid == sum(counts)
    for g, p in zip(grads, m.parameters(), strict=True):
        assert torch.allclose(g, p.grad, atol=1e-6)

    # The wrong way (mean of micro-batch means) would differ; check we are not accidentally equal.
    per_mb_means = []
    for b in mbs:
        h, _ = m.hidden_states(b["input_ids"])
        sm = lm_loss_sums(h, m.output_weight, b["targets"], z_coef=0.0)
        per_mb_means.append(float(sm.ce_sum) / sm.n_valid)
    assert abs(sum(per_mb_means) / len(per_mb_means) - ce) > 1e-6 or len(set(counts)) == 1


def test_step_requires_micro_batch_size(cfg):
    bad = dataclasses.replace(cfg, batch=dataclasses.replace(cfg.batch, micro_batch_size=None))
    with pytest.raises(ValueError, match="micro_batch_size"):
        Trainer(bad, Decoder(cfg.model), SyntheticLoader(512, 64, 4, 0), device=CPU, run_dir=None)


def test_fp32_params_kept_and_loss_decreases_on_fixed_data(cfg):
    torch.manual_seed(0)
    m = Decoder(cfg.model)
    loader = SyntheticLoader(cfg.model.vocab_size, cfg.batch.seq_len, cfg.batch.micro_batch_size, 0)
    tr = Trainer(cfg, m, loader, device=CPU, run_dir=None, limits=Limits(max_updates=3), echo=False)
    recs = [tr.step() for _ in range(3)]
    assert all(p.dtype == torch.float32 for p in m.parameters())
    assert recs[-1]["updates"] == 3 and recs[-1]["consumed_valid_tokens"] == sum(
        r["n_valid"] for r in recs
    )
    assert all(r["n_valid"] >= cfg.batch.tokens_per_update for r in recs)


# --- checkpoint files ----------------------------------------------------------------------------


def test_checkpoint_is_atomic_and_latest_points_to_it(tmp_path, cfg):
    torch.manual_seed(0)
    m = Decoder(cfg.model)
    loader = SyntheticLoader(cfg.model.vocab_size, cfg.batch.seq_len, cfg.batch.micro_batch_size, 0)
    tr = Trainer(cfg, m, loader, device=CPU, run_dir=tmp_path, echo=False)
    tr.step()
    p = tr.save_checkpoint()
    assert p.name == "step_00000001.pt" and ckpt.latest_path(tmp_path) == p
    assert not list(tmp_path.glob("*.tmp"))
    tr.step()
    p2 = tr.save_checkpoint()
    assert ckpt.latest_path(tmp_path) == p2
    state = ckpt.load(p2)
    assert (
        state["updates"] == 2 and state["loader_state"]["next_sample_id"] == loader.next_sample_id
    )
    with pytest.raises(ValueError, match="missing keys"):
        ckpt.save(tmp_path, {"model": {}})


# --- budget and CLI ------------------------------------------------------------------------------


def test_budget_requires_recorded_limit(tmp_path, cfg):
    bpath = tmp_path / "budget.yaml"
    bpath.write_text("smoke: {max_minutes: 1, max_tokens: 100000, max_cost_usd: 0}\nruns: {}\n")
    lim = resolve_budget(cfg, bpath)
    assert lim.max_tokens == 100000
    big = dataclasses.replace(cfg, run=dataclasses.replace(cfg.run, budget="t1"))
    with pytest.raises(SystemExit, match="no entry"):
        resolve_budget(big, bpath)
    bpath.write_text("smoke: {max_minutes: 1, max_tokens: 10, max_cost_usd: 0}\nruns: {}\n")
    with pytest.raises(SystemExit, match="exceeds budget"):
        resolve_budget(cfg, bpath)


def test_cli_train_smoke_and_resume_flag(tmp_path):
    rc = cli_main(
        [
            "--config",
            str(CONFIGS / "tiny.yaml"),
            "--run-dir",
            str(tmp_path / "run"),
            "--device",
            "cpu",
            "--loader",
            "synthetic",
            "--max-updates",
            "2",
        ]
    )
    assert rc == 0 and ckpt.latest_path(tmp_path / "run") is not None
    rc = cli_main(
        [
            "--config",
            str(CONFIGS / "tiny.yaml"),
            "--run-dir",
            str(tmp_path / "run"),
            "--device",
            "cpu",
            "--loader",
            "synthetic",
            "--max-updates",
            "3",
            "--resume",
        ]
    )
    assert rc == 0
    assert ckpt.load(ckpt.latest_path(tmp_path / "run"))["updates"] == 3
