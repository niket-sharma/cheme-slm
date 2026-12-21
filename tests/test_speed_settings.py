"""F8-01 speed settings: TF32 scoped to training updates, compiled blocks for training only."""

import dataclasses

import pytest
import torch

from cheme_slm.config import ConfigError, load_config
from cheme_slm.model import Decoder
from cheme_slm.model.loss import lm_loss_sums
from cheme_slm.train.data_iter import SyntheticLoader
from cheme_slm.train.loop import Trainer


@pytest.fixture
def cfg():
    return load_config("configs/tiny.yaml")


def _with_run(cfg, **kw):
    return dataclasses.replace(cfg, run=dataclasses.replace(cfg.run, **kw))


def test_defaults_keep_earlier_behaviour(cfg):
    assert cfg.run.fp32_matmul_precision == "highest" and cfg.run.compile is False
    colab = load_config("configs/t2_151m_colab.yaml")
    assert colab.run.fp32_matmul_precision == "high" and colab.run.compile is True
    laptop = load_config("configs/t2_151m.yaml")
    assert laptop.run.fp32_matmul_precision == "highest" and laptop.run.compile is False


def test_bad_precision_rejected(cfg):
    with pytest.raises(ConfigError):
        _with_run(cfg, fp32_matmul_precision="medium").validate()


def test_matmul_precision_is_restored_after_an_update(cfg):
    c = _with_run(cfg, fp32_matmul_precision="high")
    loader = SyntheticLoader(c.model.vocab_size, c.batch.seq_len, c.batch.micro_batch_size, 0)
    tr = Trainer(c, Decoder(c.model), loader, device=torch.device("cpu"), run_dir=None,
                 echo=False)  # fmt: skip
    torch.set_float32_matmul_precision("highest")
    tr.step()
    assert torch.get_float32_matmul_precision() == "highest"


def test_given_n_valid_matches_counted(cfg):
    torch.manual_seed(0)
    h = torch.randn(2, 8, 16)
    w = torch.randn(32, 16)
    t = torch.randint(0, 32, (2, 8))
    t[0, :3] = -100
    a = lm_loss_sums(h, w, t, z_coef=1e-4)
    b = lm_loss_sums(h, w, t, z_coef=1e-4, n_valid=13)
    assert a.n_valid == b.n_valid == 13 and torch.equal(a.total, b.total)


class _Counting(torch.nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block, self.calls = block, 0

    def forward(self, *a, **k):
        self.calls += 1
        return self.block(*a, **k)


def test_compiled_blocks_used_in_training_only_and_state_dict_unchanged(cfg):
    m = Decoder(cfg.model)
    keys = list(m.state_dict())
    wrappers = [_Counting(b) for b in m.blocks]
    m._compiled_blocks = wrappers  # stand-in for torch.compile'd views (same parameters)
    assert list(m.state_dict()) == keys
    ids = torch.randint(0, cfg.model.vocab_size, (1, 8))
    m.eval()
    ref, _ = m(ids)
    assert all(w.calls == 0 for w in wrappers)
    m.train()
    out, _ = m(ids)
    assert all(w.calls == 1 for w in wrappers)
    torch.testing.assert_close(out, ref)
