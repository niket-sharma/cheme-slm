"""F5-02: release bundle export, checksums, fresh-process logits reproduction and the CLI."""

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from cheme_slm.config import (
    GenerationDefaults,
    ReferenceCheck,
    ReleaseConfig,
    load_config,
    load_release_config,
)
from cheme_slm.contracts import CheckpointKeys as K
from cheme_slm.contracts import tokenizer_hash
from cheme_slm.inference import bundle as B
from cheme_slm.inference import cli
from cheme_slm.model import Decoder
from cheme_slm.posttrain.build_sft import SYSTEM
from cheme_slm.posttrain.formatting import CHAT_FORMAT_VERSION

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "artifacts" / "tokenizer"
RELEASE_T1 = ROOT / "artifacts" / "releases" / "t1"


def _tiny_config():
    cfg = load_config(ROOT / "configs" / "tiny.yaml")
    model = dataclasses.replace(cfg.model, vocab_size=32768, max_seq_len=256)
    return dataclasses.replace(cfg, model=model)


@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory):
    """A checkpoint shaped like an SFT checkpoint, holding a tiny random model."""
    torch.manual_seed(0)
    cfg = _tiny_config()
    model = Decoder(cfg.model)
    state = {
        K.MODEL: model.state_dict(),
        K.OPTIMIZER: {},
        K.CONSUMED_VALID_TOKENS: 1234,
        K.UPDATES: 7,
        K.LOADER_STATE: {},
        K.RNG: {},
        K.CONFIG: cfg,
        K.PROVENANCE: {
            "tokenizer_sha256": tokenizer_hash(TOKENIZER),
            "chat_format": CHAT_FORMAT_VERSION,
            "git_commit": "test",
        },
    }
    path = tmp_path_factory.mktemp("ckpt") / "step_00000007.pt"
    torch.save(state, path)
    return path, model


def _release(ckpt: Path, out: Path, **over) -> ReleaseConfig:
    rc = ReleaseConfig(
        name="tiny-test",
        checkpoint=str(ckpt),
        tokenizer_dir=str(TOKENIZER),
        out_dir=str(out),
        generation=GenerationDefaults(
            max_new_tokens=8, temperature=0.0, top_k=None, top_p=None, no_repeat_ngram_size=None
        ),
        reference=ReferenceCheck(prompt="Explain a steady-state material balance.", atol=1e-4),
    )
    return dataclasses.replace(rc, **over)


@pytest.fixture(scope="module")
def tiny_bundle(tiny_ckpt, tmp_path_factory):
    ckpt, _ = tiny_ckpt
    out = tmp_path_factory.mktemp("rel") / "tiny"
    B.export_bundle(_release(ckpt, out))
    return out


def test_release_config_loads():
    rc = load_release_config(ROOT / "configs" / "release_t1.yaml")
    assert rc.out_dir == "artifacts/releases/t1"
    assert rc.generation.max_new_tokens > 0 and rc.reference.atol > 0


def test_bundle_layout_and_metadata(tiny_bundle):
    for name in B.BUNDLE_FILES:
        assert (tiny_bundle / name).is_file(), name
    conf = json.loads((tiny_bundle / B.CONFIG_FILE).read_text())
    assert conf["bundle_format"] == B.BUNDLE_FORMAT
    assert conf["model"]["vocab_size"] == 32768
    assert conf["param_count"] == _tiny_config().model.param_count()
    tmpl = json.loads((tiny_bundle / B.CHAT_TEMPLATE_FILE).read_text())
    assert tmpl["version"] == CHAT_FORMAT_VERSION
    assert tmpl["system_prompts"] == SYSTEM
    gen = json.loads((tiny_bundle / B.GENERATION_FILE).read_text())
    assert gen["max_new_tokens"] == 8 and gen["temperature"] == 0.0
    assert gen["stop_tokens"] == ["<|im_end|>", "<|endoftext|>"]
    prov = json.loads((tiny_bundle / B.PROVENANCE_FILE).read_text())
    assert prov["updates"] == 7 and len(prov["checkpoint_sha256"]) == 64
    assert prov["tokenizer_sha256"] == tokenizer_hash(tiny_bundle / B.TOKENIZER_DIR)


def test_weights_are_safetensors_and_match_checkpoint(tiny_bundle, tiny_ckpt):
    _, model = tiny_ckpt
    tensors = load_file(str(tiny_bundle / B.WEIGHTS_FILE))
    ref = model.state_dict()
    assert set(tensors) == set(ref)
    for k, v in ref.items():
        assert torch.equal(tensors[k], v), k


def test_loaded_model_reproduces_logits_in_process(tiny_bundle, tiny_ckpt):
    _, model = tiny_ckpt
    b = B.load_bundle(tiny_bundle)
    ids = torch.tensor([b.tokenizer.encode("A mixer combines two streams.")])
    with torch.no_grad():
        assert torch.equal(b.model(ids)[0], model.eval()(ids)[0])


def test_fresh_process_reproduces_reference_logits(tiny_bundle):
    r = subprocess.run(
        [sys.executable, "-m", "cheme_slm.inference.bundle", "--verify", str(tiny_bundle)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    report = json.loads(r.stdout)
    assert report["ok"] and report["max_abs_diff"] <= 1e-4 and report["argmax_equal"]


def test_tampered_weights_fail_checksum(tiny_bundle, tmp_path):
    import shutil

    bad = tmp_path / "bad"
    shutil.copytree(tiny_bundle, bad)
    data = bytearray((bad / B.WEIGHTS_FILE).read_bytes())
    data[-1] ^= 0xFF
    (bad / B.WEIGHTS_FILE).write_bytes(bytes(data))
    with pytest.raises(B.BundleError, match="checksum"):
        B.load_bundle(bad)


def test_missing_and_extra_files_fail(tiny_bundle, tmp_path):
    import shutil

    miss = tmp_path / "miss"
    shutil.copytree(tiny_bundle, miss)
    (miss / B.GENERATION_FILE).unlink()
    with pytest.raises(B.BundleError, match="missing"):
        B.load_bundle(miss)
    extra = tmp_path / "extra"
    shutil.copytree(tiny_bundle, extra)
    (extra / "notes.txt").write_text("x")
    with pytest.raises(B.BundleError, match="unlisted"):
        B.load_bundle(extra)


def test_changed_reference_logits_fail_verify(tiny_bundle, tmp_path):
    """verify must actually compare logits: a perturbed model fails even with valid checksums."""
    import shutil

    from safetensors.torch import save_file

    bad = tmp_path / "perturbed"
    shutil.copytree(tiny_bundle, bad)
    w = load_file(str(bad / B.WEIGHTS_FILE))
    w["norm_final.weight"] = w["norm_final.weight"] * 1.01
    save_file(w, str(bad / B.WEIGHTS_FILE), metadata={"format": "pt"})
    B.write_checksums(bad)  # checksums now pass; only the logits check can catch it
    report = B.verify_bundle(bad)
    assert not report["ok"] and report["max_abs_diff"] > 1e-4


def test_export_refuses_tokenizer_mismatch(tiny_ckpt, tmp_path):
    ckpt, _ = tiny_ckpt
    state = torch.load(ckpt, weights_only=False)
    state[K.PROVENANCE]["tokenizer_sha256"] = "0" * 64
    other = tmp_path / "other.pt"
    torch.save(state, other)
    with pytest.raises(B.BundleError, match="tokenizer"):
        B.export_bundle(_release(other, tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def test_export_refuses_to_overwrite(tiny_bundle, tiny_ckpt):
    ckpt, _ = tiny_ckpt
    with pytest.raises(B.BundleError, match="exists"):
        B.export_bundle(_release(ckpt, tiny_bundle))


def test_cli_generates_from_bundle(tiny_bundle, capsys):
    rc = cli.main(["--bundle", str(tiny_bundle), "--prompt", "What is a mixer?", "--device", "cpu"])
    assert rc == 0
    out = capsys.readouterr().out
    assert isinstance(out, str)  # random tiny model: any text, but it must run end to end


def test_cli_chat_prompt_uses_bundle_template(tiny_bundle):
    b = B.load_bundle(tiny_bundle)
    ids = cli.prompt_ids(b, "Hi", mode="direct")
    text = b.tokenizer.decode(ids)
    assert text.startswith("<|im_start|>system\n" + SYSTEM["direct"])
    assert text.endswith("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n")


@pytest.mark.skipif(not RELEASE_T1.exists(), reason="T1 release bundle not exported yet")
def test_release_t1_bundle_verifies_in_fresh_process():
    r = subprocess.run(
        [sys.executable, "-m", "cheme_slm.inference.bundle", "--verify", str(RELEASE_T1)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    conf = json.loads((RELEASE_T1 / B.CONFIG_FILE).read_text())
    assert conf["param_count"] == 50_608_128
