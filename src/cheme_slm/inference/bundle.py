"""Self-contained release bundles (F5-02).

Export: ``uv run python -m cheme_slm.inference.bundle --config configs/release_t1.yaml``
Verify: ``uv run python -m cheme_slm.inference.bundle --verify artifacts/releases/t1``

A bundle directory holds everything needed to run the model without the repo's runs or data::

    model.safetensors             float32 weights (tied embeddings stored once)
    config.json                   bundle format, model architecture, parameter count
    tokenizer/                    the frozen tokenizer, byte-identical to the training one
    chat_template.json            chat format version, markers, per-mode system prompts
    generation_config.json        default decoding settings and stop tokens
    reference_logits.safetensors  fixed input ids and the float32 CPU logits they produce
    provenance.json               source checkpoint hash, training provenance, tokenizer hash
    README.md                     what the bundle is and how to load it
    checksums.sha256              SHA-256 of every file above

Loading checks every checksum first and refuses missing or unlisted files. ``--verify``, run
in a fresh process, recomputes the reference logits on CPU and compares them with the stored
ones within the tolerance recorded at export.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from cheme_slm.config import ModelConfig, ReleaseConfig, load_release_config
from cheme_slm.contracts import EOS_TOKEN, tokenizer_hash
from cheme_slm.contracts import CheckpointKeys as K
from cheme_slm.model import Decoder
from cheme_slm.posttrain.build_sft import SYSTEM
from cheme_slm.posttrain.formatting import (
    CHAT_FORMAT_VERSION,
    IM_END,
    IM_START,
    ROLES,
    TOOL_CALL,
    TOOL_CALL_END,
    TOOL_RESULT,
    TOOL_RESULT_END,
    render,
)
from cheme_slm.tokenization.adapter import ChemeTokenizer

BUNDLE_FORMAT = 1
WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"
TOKENIZER_DIR = "tokenizer"
CHAT_TEMPLATE_FILE = "chat_template.json"
GENERATION_FILE = "generation_config.json"
REFERENCE_FILE = "reference_logits.safetensors"
PROVENANCE_FILE = "provenance.json"
README_FILE = "README.md"
CHECKSUMS_FILE = "checksums.sha256"
BUNDLE_FILES = (
    WEIGHTS_FILE,
    CONFIG_FILE,
    f"{TOKENIZER_DIR}/tokenizer.json",
    f"{TOKENIZER_DIR}/tokenizer_meta.json",
    CHAT_TEMPLATE_FILE,
    GENERATION_FILE,
    REFERENCE_FILE,
    PROVENANCE_FILE,
    README_FILE,
)
REFERENCE_MODE = "direct"


class BundleError(RuntimeError):
    pass


@dataclass
class Bundle:
    path: Path
    model: Decoder
    tokenizer: ChemeTokenizer
    config: dict[str, Any]
    chat_template: dict[str, Any]
    generation: dict[str, Any]
    provenance: dict[str, Any]


# --- checksums -----------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _bundle_files(root: Path) -> list[str]:
    return sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file()
        and p.name != CHECKSUMS_FILE
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
    )


def write_checksums(root: Path) -> None:
    lines = [f"{_sha256(root / rel)}  {rel}\n" for rel in _bundle_files(root)]
    (root / CHECKSUMS_FILE).write_text("".join(lines), encoding="utf-8")


def check_checksums(root: Path) -> None:
    """Raise BundleError unless every file matches `checksums.sha256` exactly."""
    sums = root / CHECKSUMS_FILE
    if not sums.is_file():
        raise BundleError(f"{root}: missing {CHECKSUMS_FILE}")
    listed: dict[str, str] = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, _, rel = line.partition("  ")
        listed[rel] = digest
    missing = [rel for rel in BUNDLE_FILES if rel not in listed or not (root / rel).is_file()]
    missing += [rel for rel in listed if rel not in missing and not (root / rel).is_file()]
    if missing:
        raise BundleError(f"{root}: missing files {missing}")
    unlisted = [rel for rel in _bundle_files(root) if rel not in listed]
    if unlisted:
        raise BundleError(f"{root}: unlisted files {unlisted}")
    bad = [rel for rel, digest in listed.items() if _sha256(root / rel) != digest]
    if bad:
        raise BundleError(f"{root}: checksum mismatch for {bad}")


# --- prompts -------------------------------------------------------------------------------------


def chat_template() -> dict[str, Any]:
    return {
        "version": CHAT_FORMAT_VERSION,
        "roles": list(ROLES),
        "message": f"{IM_START}{{role}}\\n{{body}}{IM_END}\\n",
        "generation_prompt": f"{IM_START}assistant\\n",
        "markers": {
            "im_start": IM_START,
            "im_end": IM_END,
            "tool_call": [TOOL_CALL, TOOL_CALL_END],
            "tool_result": [TOOL_RESULT, TOOL_RESULT_END],
            "eos": EOS_TOKEN,
        },
        "special_tokens_by_id_only": True,
        "system_prompts": dict(SYSTEM),
    }


def chat_prompt_ids(
    tok: ChemeTokenizer, template: dict[str, Any], prompt: str, mode: str
) -> list[int]:
    """System prompt for `mode` + one user message + the assistant header."""
    if template["version"] != CHAT_FORMAT_VERSION:
        raise BundleError(
            f"bundle chat format {template['version']!r}; this code renders {CHAT_FORMAT_VERSION}"
        )
    systems = template["system_prompts"]
    if mode not in systems:
        raise BundleError(f"unknown mode {mode!r}; bundle has {sorted(systems)}")
    msgs = [{"role": "system", "content": systems[mode]}, {"role": "user", "content": prompt}]
    return render(tok, msgs, add_generation_prompt=True).ids


# --- load / verify -------------------------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_bundle(path: str | Path, device: str | torch.device = "cpu") -> Bundle:
    root = Path(path)
    check_checksums(root)
    conf = _read_json(root / CONFIG_FILE)
    if conf.get("bundle_format") != BUNDLE_FORMAT:
        raise BundleError(f"bundle_format {conf.get('bundle_format')!r}, expected {BUNDLE_FORMAT}")
    mcfg = ModelConfig(**conf["model"])
    mcfg.validate()
    tok = ChemeTokenizer.load(root / TOKENIZER_DIR)
    if tok.vocab_size != mcfg.vocab_size:
        raise BundleError(f"tokenizer vocab {tok.vocab_size} != model vocab {mcfg.vocab_size}")
    model = Decoder(mcfg)
    weights = load_file(str(root / WEIGHTS_FILE), device="cpu")
    model.load_state_dict(weights, strict=True)
    model.to(device).eval()
    template = _read_json(root / CHAT_TEMPLATE_FILE)
    if template.get("version") != CHAT_FORMAT_VERSION:
        raise BundleError(f"chat format {template.get('version')!r} != {CHAT_FORMAT_VERSION}")
    return Bundle(
        path=root,
        model=model,
        tokenizer=tok,
        config=conf,
        chat_template=template,
        generation=_read_json(root / GENERATION_FILE),
        provenance=_read_json(root / PROVENANCE_FILE),
    )


@torch.no_grad()
def _logits(model: Decoder, ids: torch.Tensor) -> torch.Tensor:
    return model(ids)[0].float()


def verify_bundle(path: str | Path) -> dict[str, Any]:
    """Checksums, then recompute the reference logits on CPU float32 and compare."""
    b = load_bundle(path, device="cpu")
    ref = load_file(str(b.path / REFERENCE_FILE))
    atol = float(b.config["reference"]["atol"])
    got = _logits(b.model, ref["input_ids"])
    diff = float((got - ref["logits"]).abs().max())
    argmax_equal = bool(torch.equal(got.argmax(-1), ref["logits"].argmax(-1)))
    return {
        "ok": diff <= atol and argmax_equal,
        "bundle": str(b.path),
        "n_tokens": int(ref["input_ids"].shape[1]),
        "max_abs_diff": diff,
        "atol": atol,
        "argmax_equal": argmax_equal,
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
    }


# --- export --------------------------------------------------------------------------------------


def _readme(rc: ReleaseConfig, conf: dict[str, Any], prov: dict[str, Any]) -> str:
    m = conf["model"]
    return f"""# {rc.name}

Release bundle (format {BUNDLE_FORMAT}) exported from `{prov["checkpoint"]}`
(update {prov["updates"]}, git `{prov["training"].get("git_commit")}`).

- Decoder-only transformer, {conf["param_count"]:,} parameters: {m["n_layers"]} layers,
  width {m["d_model"]}, {m["n_heads"]}/{m["n_kv_heads"]} query/KV heads, context
  {m["max_seq_len"]} tokens, tied embeddings. Weights: float32 safetensors.
- Tokenizer: byte-level BPE, {m["vocab_size"]:,} tokens, SHA-256 `{prov["tokenizer_sha256"]}`.
- Chat format `{CHAT_FORMAT_VERSION}` (see `chat_template.json`); modes: direct, calculate,
  grounded. Special tokens are inserted by id; typed marker text stays plain text.
- Default decoding: `generation_config.json`.

Load and run it from the `cheme-slm` repo:

```
uv run python -m cheme_slm.inference.bundle --verify <bundle>
uv run python -m cheme_slm.inference.cli --bundle <bundle> --prompt "..."
```

Status: not yet evaluated on the held-out test families (F7-01). Training-data license
sign-off is pending, so this bundle is for local use only and is not published.
"""


def export_bundle(rc: ReleaseConfig) -> Path:
    out = Path(rc.out_dir)
    if out.exists():
        raise BundleError(f"{out} exists; remove it to re-export")
    ckpt_path = Path(rc.checkpoint)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = state[K.CONFIG]
    mcfg: ModelConfig = cfg.model
    tok_dir = Path(rc.tokenizer_dir)
    tok_hash = tokenizer_hash(tok_dir)
    trained_hash = state[K.PROVENANCE].get("tokenizer_sha256")
    if trained_hash != tok_hash:
        raise BundleError(
            f"tokenizer hash {tok_hash[:12]}… differs from the checkpoint's "
            f"{str(trained_hash)[:12]}…"
        )
    tok = ChemeTokenizer.load(tok_dir)
    if tok.vocab_size != mcfg.vocab_size:
        raise BundleError(f"tokenizer vocab {tok.vocab_size} != model vocab {mcfg.vocab_size}")
    model = Decoder(mcfg)
    model.load_state_dict(state[K.MODEL], strict=True)
    model.float().eval()

    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        weights = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
        save_file(weights, str(tmp / WEIGHTS_FILE), metadata={"format": "pt"})
        shutil.copytree(tok_dir, tmp / TOKENIZER_DIR)
        conf = {
            "bundle_format": BUNDLE_FORMAT,
            "name": rc.name,
            "architecture": "cheme_slm.model.Decoder",
            "dtype": "float32",
            "model": dataclasses.asdict(mcfg),
            "param_count": mcfg.param_count(),
            "reference": {
                "prompt": rc.reference.prompt,
                "mode": REFERENCE_MODE,
                "device": "cpu",
                "atol": rc.reference.atol,
            },
        }
        if conf["param_count"] != sum(p.numel() for p in model.parameters()):
            raise BundleError("parameter count mismatch")
        template = chat_template()
        gen = {**dataclasses.asdict(rc.generation), "stop_tokens": [IM_END, EOS_TOKEN]}
        prov = {
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": _sha256(ckpt_path),
            "updates": int(state[K.UPDATES]),
            "consumed_valid_tokens": int(state[K.CONSUMED_VALID_TOKENS]),
            "tokenizer_sha256": tok_hash,
            "training": state[K.PROVENANCE],
            "exported_with_torch": torch.__version__,
        }
        for name, obj in (
            (CONFIG_FILE, conf),
            (CHAT_TEMPLATE_FILE, template),
            (GENERATION_FILE, gen),
            (PROVENANCE_FILE, prov),
        ):
            (tmp / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        (tmp / README_FILE).write_text(_readme(rc, conf, prov), encoding="utf-8")

        # Reference logits come from the bundle's own files, not the in-memory checkpoint.
        rmodel = Decoder(mcfg)
        rmodel.load_state_dict(load_file(str(tmp / WEIGHTS_FILE)), strict=True)
        rtok = ChemeTokenizer.load(tmp / TOKENIZER_DIR)
        ids = chat_prompt_ids(rtok, template, rc.reference.prompt, REFERENCE_MODE)
        if len(ids) > mcfg.max_seq_len:
            raise BundleError("reference prompt exceeds the model context")
        x = torch.tensor([ids], dtype=torch.int64)
        save_file(
            {"input_ids": x, "logits": _logits(rmodel.eval(), x).contiguous()},
            str(tmp / REFERENCE_FILE),
        )
        write_checksums(tmp)
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--config", help="release YAML: export a bundle")
    g.add_argument("--verify", help="bundle directory: check files and reference logits")
    args = ap.parse_args(argv)
    try:
        if args.config:
            out = export_bundle(load_release_config(args.config))
            report = verify_bundle(out)
        else:
            report = verify_bundle(args.verify)
    except BundleError as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
