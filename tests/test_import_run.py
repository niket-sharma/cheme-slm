"""F8-01: importing the Colab run refuses anything unfinished, mismatched or ungated."""

import dataclasses
import json
from pathlib import Path

import pytest
import torch

from cheme_slm.config import load_config
from cheme_slm.contracts import CheckpointKeys as K
from cheme_slm.contracts import tokenizer_hash
from cheme_slm.tools.import_run import import_run
from cheme_slm.train import checkpoint as ckpt

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "t2_151m.yaml"
CFG = load_config(CONFIG)


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    (tmp_path / "reports").mkdir()

    def make(passed=True, **over):
        run = tmp_path / "src" / "runs" / "t2"
        st = dict.fromkeys(K.ALL)
        st |= {
            K.UPDATES: 5,
            K.CONSUMED_VALID_TOKENS: CFG.schedule.total_tokens,
            K.CONFIG: CFG,
            K.MODEL: {"w": torch.ones(2)},
            K.PROVENANCE: {
                "tokenizer_sha256": tokenizer_hash(CFG.data.tokenizer_dir),
                "git_commit": "abc",
            },
        }
        ckpt.save(run, st | over)
        (run / "gate_scale.json").write_text(
            json.dumps({"passed": passed, "checks": [{"name": "c", "ok": passed}]})
        )
        (tmp_path / "src" / "reports").mkdir()
        (tmp_path / "src" / "reports" / "t2.md").write_text("report")
        return run

    def go(allow=False):
        src, out = tmp_path / "src", tmp_path / "out" / "t2"
        return import_run(src, CONFIG, out, tmp_path / "reports", allow)

    return make, go, tmp_path


def test_import_keeps_the_previous_run(case):
    make, go, tmp = case
    run = make()
    (run / "latest").rename(run / "latest.txt")  # as some browsers save it
    old = tmp / "out" / "t2"
    old.mkdir(parents=True)
    (old / "mine").write_text("x")
    assert go() == old / "step_00000005.pt"
    assert ckpt.latest_path(old) == old / "step_00000005.pt"
    assert (tmp / "out" / "t2_replaced" / "mine").read_text() == "x"
    assert (tmp / "reports" / "t2.md").read_text() == "report"


@pytest.mark.parametrize(
    ("over", "msg"),
    [
        ({K.CONSUMED_VALID_TOKENS: 10}, "not finished"),
        ({K.MODEL: {"w": torch.tensor([float("nan")])}}, "non-finite"),
        ({K.PROVENANCE: {"tokenizer_sha256": "x"}}, "different tokenizer"),
        (
            {K.CONFIG: dataclasses.replace(CFG, model=dataclasses.replace(CFG.model, n_layers=1))},
            "model shape",
        ),
    ],
)
def test_bad_checkpoints_are_refused_even_with_the_override(case, over, msg):
    make, go, tmp = case
    make(**over)
    with pytest.raises(SystemExit, match=msg):
        go(allow=True)
    assert not (tmp / "out").exists()


def test_failed_gate_needs_the_override(case):
    make, go, _ = case
    make(passed=False)
    with pytest.raises(SystemExit, match="gate failed"):
        go()
    assert go(allow=True).is_file()


def test_f8_02_configs_agree():
    """Base checkpoint, SFT schedule and bundle paths line up without the weights present."""
    from cheme_slm.config import load_release_config

    sft, t1 = (
        load_config(ROOT / "configs/t2_sft.yaml"),
        load_config(ROOT / "configs/t1_sft_v2.yaml"),
    )
    assert sft.model == CFG.model and sft.schedule == t1.schedule and sft.optim == t1.optim
    assert sft.sft.data_dir == t1.sft.data_dir
    steps = -(-CFG.schedule.total_tokens // CFG.batch.tokens_per_update)
    assert sft.sft.base_checkpoint == f"runs/t2/step_{steps:08d}.pt"
    rel = load_release_config(ROOT / "configs/release_t2.yaml")
    assert Path(rel.checkpoint).parent == Path(sft.sft.run_dir)
