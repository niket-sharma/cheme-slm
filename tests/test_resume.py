"""N updates straight vs N/2 -> checkpoint -> resume -> N/2 (fast plan F2-02)."""

from pathlib import Path

import pytest
import torch

from cheme_slm.config import load_config
from cheme_slm.model import Decoder
from cheme_slm.train import checkpoint as ckpt
from cheme_slm.train.data_iter import SyntheticLoader
from cheme_slm.train.loop import Limits, Trainer

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CPU = torch.device("cpu")
N = 8
WEIGHT_TOL = 1e-6  # CPU, same kernels, same order: expected to be exact; tolerance stated anyway


def _make(cfg, run_dir, max_updates):
    torch.manual_seed(cfg.run.seed)
    model = Decoder(cfg.model)
    loader = SyntheticLoader(
        cfg.model.vocab_size,
        cfg.batch.seq_len,
        cfg.batch.micro_batch_size,
        cfg.run.seed,
        valid_fraction=0.8,
    )
    return Trainer(
        cfg,
        model,
        loader,
        device=CPU,
        run_dir=run_dir,
        limits=Limits(max_updates=max_updates),
        keep_trace=True,
        echo=False,
    )


def test_resume_reproduces_straight_run(tmp_path):
    cfg = load_config(CONFIGS / "tiny.yaml")

    straight = _make(cfg, tmp_path / "a", N)
    assert straight.train() == "max_updates"

    half = _make(cfg, tmp_path / "b", N // 2)
    assert half.train() == "max_updates"
    path = ckpt.latest_path(tmp_path / "b")
    assert path is not None and ckpt.load(path)["updates"] == N // 2

    resumed = _make(cfg, tmp_path / "b", N)
    resumed.load_checkpoint(ckpt.load(path))
    assert resumed.state.updates == N // 2
    assert resumed.train() == "max_updates"

    trace_a = straight.state.trace
    trace_b = half.state.trace + resumed.state.trace
    assert len(trace_a) == len(trace_b) == N
    for (ids_a, n_a, lr_a), (ids_b, n_b, lr_b) in zip(trace_a, trace_b, strict=True):
        assert ids_a == ids_b, "consumed sample ids differ"
        assert n_a == n_b, "token counters differ"
        assert lr_a == lr_b, "LR sequence differs"
    assert straight.state.consumed_valid_tokens == resumed.state.consumed_valid_tokens

    sa, sb = straight.model.state_dict(), resumed.model.state_dict()
    for k in sa:
        assert torch.allclose(sa[k], sb[k], atol=WEIGHT_TOL, rtol=0), k
    # optimizer moments too
    oa, ob = straight.opt.state_dict()["state"], resumed.opt.state_dict()["state"]
    for k in oa:
        assert torch.allclose(oa[k]["exp_avg"], ob[k]["exp_avg"], atol=WEIGHT_TOL, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_rng_state_restores_after_cuda_map_location(tmp_path):
    """F4-01 bug: torch.load(map_location='cuda') moves the CPU RNG ByteTensor to the GPU."""
    st = ckpt.rng_state()
    torch.save(st, tmp_path / "rng.pt")
    loaded = torch.load(tmp_path / "rng.pt", map_location="cuda", weights_only=False)
    expected = torch.rand(4)
    ckpt.set_rng_state(loaded)
    assert torch.equal(torch.rand(4), expected)
