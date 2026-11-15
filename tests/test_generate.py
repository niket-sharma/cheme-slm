from pathlib import Path

import pytest
import torch

from cheme_slm.config import load_model_config
from cheme_slm.inference.generate import GenerationConfig, generate
from cheme_slm.inference.sampling import filter_logits, sample_next
from cheme_slm.model import Decoder

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Decoder(load_model_config(CONFIGS / "tiny.yaml")).eval()


def test_cached_and_uncached_greedy_match(model):
    torch.manual_seed(1)
    prompt = torch.randint(0, 512, (2, 7))
    g = GenerationConfig(max_new_tokens=20, eos_id=None)
    a = generate(model, prompt, g, use_cache=True)
    b = generate(model, prompt, g, use_cache=False)
    assert a.shape == (2, 20) and torch.equal(a, b)


def test_cached_logits_use_true_positions(model):
    """Each cached decode step must equal the full-sequence forward at that position."""
    prompt = torch.randint(0, 512, (1, 5))
    g = GenerationConfig(max_new_tokens=6, eos_id=None)
    new = generate(model, prompt, g)
    full = torch.cat((prompt, new), dim=1)
    logits, _ = model(full)
    # greedy choice at position t predicts token t+1 of the generated sequence
    for t in range(4, full.shape[1] - 1):
        assert int(logits[0, t].argmax()) == int(full[0, t + 1])


def test_eos_stops_each_row_and_pads(model):
    prompt = torch.randint(0, 512, (2, 4))
    g = GenerationConfig(max_new_tokens=30, eos_id=None)
    free = generate(model, prompt, g)
    eos = int(free[0, 3])  # make the 4th generated token of row 0 the EOS
    g2 = GenerationConfig(max_new_tokens=30, eos_id=eos)
    stopped = generate(model, prompt, g2)
    assert stopped.shape[1] <= 30
    assert int(stopped[0, 3]) == eos and bool((stopped[0, 4:] == eos).all())
    assert torch.equal(stopped[0, :4], free[0, :4])


def test_max_new_tokens_and_context_limit(model):
    prompt = torch.randint(0, 512, (1, 3))
    assert generate(model, prompt, GenerationConfig(max_new_tokens=5, eos_id=None)).shape == (1, 5)
    long_prompt = torch.randint(0, 512, (1, model.cfg.max_seq_len - 2))
    out = generate(model, long_prompt, GenerationConfig(max_new_tokens=10, eos_id=None))
    assert out.shape == (1, 2), "never exceed max_seq_len"
    with pytest.raises(ValueError):
        generate(model, prompt[:, :0], GenerationConfig(max_new_tokens=1, eos_id=None))


def test_temperature_zero_is_argmax():
    logits = torch.tensor([[0.1, 2.0, -1.0], [3.0, 0.0, 0.0]])
    assert sample_next(logits).tolist() == [1, 0]


def test_top_k_and_top_p_filters():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    k = filter_logits(logits, top_k=2)
    assert torch.isfinite(k[0, :2]).all() and torch.isinf(k[0, 2:]).all()
    p = filter_logits(
        logits, top_p=0.7
    )  # 0.5 kept, 0.3 kept (cum before = 0.5 <= 0.7), 0.15 dropped
    assert torch.isfinite(p[0, :2]).all() and torch.isinf(p[0, 2:]).all()
    tiny = filter_logits(logits, top_p=0.01)
    assert torch.isfinite(tiny[0, 0]) and torch.isinf(tiny[0, 1:]).all(), "first token always kept"


def test_sampling_is_reproducible_and_respects_filters():
    torch.manual_seed(0)
    logits = torch.randn(4, 50)
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    a = sample_next(logits, temperature=1.0, top_k=5, generator=g1)
    b = sample_next(logits, temperature=1.0, top_k=5, generator=g2)
    assert torch.equal(a, b)
    allowed = torch.topk(logits, 5, dim=-1).indices
    for _ in range(50):
        s = sample_next(logits, temperature=1.5, top_k=5, generator=g1)
        assert all(int(s[i]) in allowed[i].tolist() for i in range(4))
    assert torch.equal(
        sample_next(logits, temperature=1.0, top_k=1, generator=g1), logits.argmax(-1)
    )
