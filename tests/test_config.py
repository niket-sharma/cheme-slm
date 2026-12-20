from pathlib import Path

import pytest
import yaml

from cheme_slm.config import ConfigError, load_config, load_model_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("name", ["tiny", "t1_50m", "t2_151m", "lr_probe", "lr_probe_t2"])
def test_shipped_configs_load_and_validate(name):
    cfg = load_config(CONFIGS / f"{name}.yaml")
    assert cfg.name == name
    assert cfg.schedule.decay_start_tokens <= cfg.schedule.total_tokens


@pytest.mark.parametrize(
    ("name", "expected"),
    [("t1_50m", 50_608_128), ("t2_151m", 151_028_992)],
)
def test_analytic_param_counts_match_spec(name, expected):
    assert load_model_config(CONFIGS / f"{name}.yaml").param_count() == expected


def test_param_count_without_qk_norm_matches_spec():
    import dataclasses

    m = load_model_config(CONFIGS / "t1_50m.yaml")
    assert dataclasses.replace(m, qk_norm=False).param_count() == 50_606_592
    m2 = load_model_config(CONFIGS / "t2_151m.yaml")
    assert dataclasses.replace(m2, qk_norm=False).param_count() == 151_026_432


def test_t1_warmup_is_not_copied_from_t2():
    t1 = load_config(CONFIGS / "t1_50m.yaml")
    frac = t1.schedule.warmup_tokens / t1.schedule.total_tokens
    assert frac <= 0.05, "warmup must be sized for the 1.5B run (fast plan §3)"
    assert t1.schedule.decay_start_tokens == int(0.85 * t1.schedule.total_tokens)


def _write(tmp_path: Path, mutate) -> Path:
    raw = yaml.safe_load((CONFIGS / "tiny.yaml").read_text())
    mutate(raw)
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(raw))
    return p


def test_unknown_key_rejected(tmp_path):
    p = _write(tmp_path, lambda r: r["model"].__setitem__("n_head", 4))
    with pytest.raises(ConfigError, match="unknown keys"):
        load_config(p)


def test_missing_key_rejected(tmp_path):
    p = _write(tmp_path, lambda r: r["optim"].pop("grad_clip"))
    with pytest.raises(ConfigError, match="missing required key"):
        load_config(p)


def test_head_dim_mismatch_rejected(tmp_path):
    p = _write(tmp_path, lambda r: r["model"].__setitem__("head_dim", 12))
    with pytest.raises(ConfigError, match="d_model"):
        load_config(p)


def test_mixture_must_sum_to_one(tmp_path):
    p = _write(tmp_path, lambda r: r["data"]["mixture"]["ab"].__setitem__("web", 0.9))
    with pytest.raises(ConfigError, match="sum to"):
        load_config(p)


def test_schedule_order_enforced(tmp_path):
    p = _write(tmp_path, lambda r: r["schedule"].__setitem__("warmup_tokens", 10**9))
    with pytest.raises(ConfigError, match="warmup_tokens"):
        load_config(p)


def test_bool_not_accepted_as_int(tmp_path):
    p = _write(tmp_path, lambda r: r["model"].__setitem__("n_layers", True))
    with pytest.raises(ConfigError, match="expected an integer"):
        load_config(p)
