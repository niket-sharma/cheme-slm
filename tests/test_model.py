import dataclasses
import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from cheme_slm.config import load_model_config
from cheme_slm.model.attention import attend
from cheme_slm.model.decoder import Decoder
from cheme_slm.model.rope import apply_rope, rope_cache

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
torch.manual_seed(0)


@pytest.fixture(scope="module")
def tiny_cfg():
    return load_model_config(CONFIGS / "tiny.yaml")


@pytest.fixture(scope="module")
def model(tiny_cfg):
    torch.manual_seed(0)
    return Decoder(tiny_cfg).eval()


def _reference_attention(q, k, v, causal=True):
    """Explicit-mask softmax attention with explicit GQA head repetition."""
    rep = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(rep, dim=1)
    v = v.repeat_interleave(rep, dim=1)
    att = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    if causal:
        t = q.shape[-2]
        mask = torch.ones(t, t, dtype=torch.bool).tril()
        att = att.masked_fill(~mask, float("-inf"))
    return att.softmax(-1) @ v


def test_future_tokens_never_change_earlier_outputs(model, tiny_cfg):
    ids = torch.randint(0, tiny_cfg.vocab_size, (2, 32))
    with torch.no_grad():
        a, _ = model(ids)
        for t in (0, 7, 20):
            ids2 = ids.clone()
            ids2[:, t + 1 :] = torch.randint(0, tiny_cfg.vocab_size, ids2[:, t + 1 :].shape)
            b, _ = model(ids2)
            assert torch.allclose(a[:, : t + 1], b[:, : t + 1], atol=1e-5), f"leak at {t}"
            assert not torch.allclose(a[:, t + 1 :], b[:, t + 1 :])


def test_sdpa_matches_explicit_mask_reference():
    q = torch.randn(2, 4, 16, 8)
    k = torch.randn(2, 4, 16, 8)
    v = torch.randn(2, 4, 16, 8)
    assert torch.allclose(attend(q, k, v, is_causal=True), _reference_attention(q, k, v), atol=1e-5)


def test_gqa_matches_explicit_head_repetition():
    q = torch.randn(2, 8, 16, 8)
    k = torch.randn(2, 2, 16, 8)
    v = torch.randn(2, 2, 16, 8)
    assert torch.allclose(attend(q, k, v, is_causal=True), _reference_attention(q, k, v), atol=1e-5)
    # also equals plain SDPA on the repeated heads
    plain = F.scaled_dot_product_attention(
        q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1), is_causal=True
    )
    assert torch.allclose(attend(q, k, v, is_causal=True), plain, atol=1e-5)


def test_rope_matches_direct_rotation():
    d, t, theta = 16, 12, 10000.0
    cos, sin = rope_cache(64, d, theta)
    x = torch.randn(1, 2, t, d)
    out = apply_rope(x, cos, sin)
    # Direct: pair (x[i], x[i+d/2]) as a complex number rotated by pos * theta^(-2i/d)
    half = d // 2
    z = torch.complex(x[..., :half], x[..., half:])
    freqs = theta ** (-torch.arange(0, d, 2).float() / d)
    ang = torch.arange(t).float()[:, None] * freqs[None]
    rot = z * torch.polar(torch.ones_like(ang), ang)
    ref = torch.cat((rot.real, rot.imag), dim=-1)
    assert torch.allclose(out, ref, atol=1e-5)
    # positions offset: position p via `positions` equals row p of the default
    out_off = apply_rope(x[..., 5:6, :], cos, sin, positions=torch.tensor([5]))
    assert torch.allclose(out_off, out[..., 5:6, :], atol=1e-6)


def test_rope_preserves_norm_and_relative_dot_products():
    d = 16
    cos, sin = rope_cache(64, d, 10000.0)
    q = torch.randn(1, 1, 1, d).expand(1, 1, 10, d)
    k = torch.randn(1, 1, 1, d).expand(1, 1, 10, d)
    rq, rk = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    assert torch.allclose(rq.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    # dot(q_m, k_n) depends only on m - n
    s = rq[0, 0] @ rk[0, 0].T
    assert torch.allclose(s[3, 1], s[7, 5], atol=1e-4) and torch.allclose(
        s[2, 0], s[9, 7], atol=1e-4
    )


def test_embeddings_and_output_projection_share_storage(model):
    assert model.lm_head is None
    assert model.output_weight is model.embed.weight
    assert model.output_weight.data_ptr() == model.embed.weight.data_ptr()
    with torch.no_grad():
        model.embed.weight[3, 0] += 1.0
        assert model.output_weight[3, 0] == model.embed.weight[3, 0]
        model.embed.weight[3, 0] -= 1.0


def test_gradients_reach_every_parameter(tiny_cfg):
    torch.manual_seed(1)
    m = Decoder(tiny_cfg)
    ids = torch.randint(0, tiny_cfg.vocab_size, (2, 16))
    logits, _ = m(ids)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, f"zero gradient: {name}"


def test_instantiated_count_matches_analytic(tiny_cfg):
    m = Decoder(tiny_cfg)
    assert m.num_unique_params() == tiny_cfg.param_count()
    untied = dataclasses.replace(tiny_cfg, tie_embeddings=False)
    assert Decoder(untied).num_unique_params() == untied.param_count()
    no_qk = dataclasses.replace(tiny_cfg, qk_norm=False)
    assert Decoder(no_qk).num_unique_params() == no_qk.param_count()


@pytest.mark.parametrize(("name", "expected"), [("t1_50m", 50_608_128), ("t2_151m", 151_028_992)])
def test_t1_t2_exact_counts_on_meta_device(name, expected):
    from cheme_slm.model.count_params import instantiated_count

    cfg = load_model_config(CONFIGS / f"{name}.yaml")
    assert instantiated_count(cfg) == expected == cfg.param_count()


def test_residual_projections_use_scaled_init(tiny_cfg):
    torch.manual_seed(2)
    m = Decoder(dataclasses.replace(tiny_cfg, d_model=256, n_heads=16, head_dim=16, ffn_hidden=704))
    std_o = m.blocks[0].attn.wo.weight.std().item()
    std_q = m.blocks[0].attn.wq.weight.std().item()
    assert abs(std_q - 0.02) < 0.002
    assert abs(std_o - 0.02 / math.sqrt(2 * tiny_cfg.n_layers)) < 0.002
    assert torch.all(m.norm_final.weight == 1)


def test_kv_cache_incremental_matches_full_forward(model, tiny_cfg):
    ids = torch.randint(0, tiny_cfg.vocab_size, (1, 12))
    with torch.no_grad():
        full, _ = model(ids)
        pre, kvs = model(ids[:, :8])
        step, kvs = model(ids[:, 8:9], start_pos=8, past_kvs=kvs)
        chunk, kvs = model(ids[:, 9:12], start_pos=9, past_kvs=kvs)
    assert torch.allclose(pre, full[:, :8], atol=1e-5)
    assert torch.allclose(step, full[:, 8:9], atol=1e-5)
    assert torch.allclose(chunk, full[:, 9:12], atol=1e-5)
    with pytest.raises(ValueError, match="start_pos"):
        model(ids[:, 8:9], start_pos=3, past_kvs=kvs)


def test_sequence_longer_than_context_rejected(model, tiny_cfg):
    with pytest.raises(ValueError, match="max_seq_len"):
        model(torch.zeros(1, tiny_cfg.max_seq_len + 1, dtype=torch.long))
