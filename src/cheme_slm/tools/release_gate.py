"""Release gates (fast plan §4.4). Only the `model` gate (G-A, F4-02) exists so far.

    uv run python -m cheme_slm.tools.release_gate --stage model \
        --run-dir runs/t1 --out reports/t1.md

Gate `model` passes only if all of these hold for the run's latest checkpoint:
- loss finite throughout: every logged CE, z-loss and grad norm is finite (the trainer also
  raises on a non-finite update loss, so an unfinished run never reaches this gate);
- the run consumed `schedule.total_tokens`;
- final held-out CE (phase-ab mixture-weighted) is below the unigram CE of the same rows, where
  the unigram model is fitted on those rows themselves (their empirical entropy: the strict bar);
- per-bucket held-out CE is reported for every bucket;
- the checkpoint reloads with matching logits: FP32 logits on a fixed probe, recomputed from the
  checkpoint on disk, match those the trainer recorded at the end of the run;
- a reloaded model generates through its own tokenizer, whose hash matches the provenance;
- the provenance hashes (config, tokenizer, shard manifest, git commit) are present.

Results go to `<run-dir>/gate_model.json` and a Markdown report; the exit code is 0 only on pass.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

from cheme_slm.config import Config
from cheme_slm.contracts import CheckpointKeys as K
from cheme_slm.contracts import tokenizer_hash
from cheme_slm.inference.generate import GenerationConfig, generate
from cheme_slm.model import Decoder
from cheme_slm.train import checkpoint as ckpt
from cheme_slm.train.cli import EVAL_LOG, FINGERPRINT, pick_device, shard_loader
from cheme_slm.train.evaluate import evaluate_buckets, logit_fingerprint, unigram_ce, weighted_ce

# FP32, same device, eval mode: the recomputation differs only by kernel nondeterminism.
LOGIT_ATOL = 1e-4
PROVENANCE_HASHES = ("config_sha256", "tokenizer_sha256", "shards_manifest_sha256")
PROMPTS = (
    "The heat duty of the reboiler is",
    "In a continuous stirred-tank reactor,",
    "The ideal gas law states that",
)
GEN_TOKENS = 48


def check_finite_metrics(path: Path) -> tuple[bool, int]:
    """(all finite, records read) over metrics.jsonl; a missing or empty log fails."""
    if not path.exists():
        return False, 0
    n, ok = 0, True
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        n += 1
        rec = json.loads(line)
        for k in ("ce", "z_loss", "grad_norm"):
            v = rec.get(k)
            if v is not None and not math.isfinite(float(v)):
                ok = False
    return ok and n > 0, n


def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail}


def gate_model(run_dir: Path, device: torch.device, tokenizer: str | None) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    path = ckpt.latest_path(run_dir)
    if path is None:
        raise SystemExit(f"no checkpoint under {run_dir}")
    state = ckpt.load(path, map_location="cpu")
    cfg: Config = state[K.CONFIG]
    prov = state[K.PROVENANCE] or {}

    finite, n_rec = check_finite_metrics(run_dir / "metrics.jsonl")
    checks.append(_check("loss finite", finite, f"{n_rec} logged updates"))
    consumed = int(state[K.CONSUMED_VALID_TOKENS])
    checks.append(_check("run complete", consumed >= cfg.schedule.total_tokens,
                         f"{consumed:,} of {cfg.schedule.total_tokens:,} valid tokens; "
                         f"{state[K.UPDATES]} updates"))  # fmt: skip

    model = Decoder(cfg.model)
    model.load_state_dict(state[K.MODEL])
    model.to(device).eval()

    if cfg.eval is None:
        raise SystemExit("the run's config has no eval section")
    ev = cfg.eval
    per = evaluate_buckets(model, shard_loader(cfg, "val", ev.micro_batch_size),
                           ev.rows_per_bucket, ev.micro_batch_size, device,
                           chunk_size=ev.loss_chunk_size)  # fmt: skip
    uni = unigram_ce(shard_loader(cfg, "val", ev.micro_batch_size), ev.rows_per_bucket,
                     ev.micro_batch_size, cfg.model.vocab_size)  # fmt: skip
    weights = cfg.data.mixture["ab"]
    w_ce, w_uni = weighted_ce(per, weights), weighted_ce(uni, weights)
    checks.append(_check("beats unigram", w_ce < w_uni,
                         f"weighted held-out CE {w_ce:.4f} vs unigram {w_uni:.4f}"))  # fmt: skip
    reported = all(math.isfinite(per[b]["ce"]) and per[b]["tokens"] > 0 for b in weights)
    checks.append(_check("per-bucket CE reported", reported and set(per) == set(weights),
                         ", ".join(f"{b} {per[b]['ce']:.3f}" for b in sorted(per))))  # fmt: skip

    fp_path = run_dir / FINGERPRINT
    if fp_path.exists():
        fp = torch.load(fp_path, map_location="cpu", weights_only=False)
        same_ckpt = fp["checkpoint"] == path.name
        got = logit_fingerprint(model, fp["input_ids"].to(device))
        diff = float((got - fp["logits"]).abs().max())
        checks.append(_check("reload logits match", same_ckpt and diff <= LOGIT_ATOL,
                             f"max |Δlogit| {diff:.2e} (tol {LOGIT_ATOL:g}) on "
                             f"{fp['input_ids'].shape[1]} tokens; recorded on {fp['device']}, "
                             f"checkpoint {fp['checkpoint']} vs latest {path.name}"))  # fmt: skip
    else:
        checks.append(_check("reload logits match", False, f"{fp_path} missing"))

    missing = [k for k in PROVENANCE_HASHES if not prov.get(k)] + (
        [] if prov.get("git_commit") else ["git_commit"]
    )
    checks.append(_check("provenance", not missing,
                         "missing " + ", ".join(missing) if missing else
                         ", ".join(f"{k} {str(prov[k])[:12]}…" for k in
                                   (*PROVENANCE_HASHES, "git_commit"))))  # fmt: skip

    samples: list[dict[str, str]] = []
    if tokenizer is not None:
        from cheme_slm.tokenization.adapter import ChemeTokenizer

        tok_dir = Path(tokenizer)
        tok = ChemeTokenizer.load(tok_dir)
        hash_ok = tokenizer_hash(tok_dir) == prov.get("tokenizer_sha256")
        gen_ok = hash_ok and tok.vocab_size == cfg.model.vocab_size
        for prompt in PROMPTS:
            ids = torch.tensor([tok.encode(prompt)], device=device)
            new = generate(model, ids, GenerationConfig(GEN_TOKENS, eos_id=tok.eos_id))
            text = tok.decode(new[0].tolist())
            gen_ok = gen_ok and new.shape[1] > 0 and int(new.max()) < cfg.model.vocab_size
            samples.append({"prompt": prompt, "completion": text})
        checks.append(_check("generates via own tokenizer", gen_ok,
                             f"tokenizer hash {'matches' if hash_ok else 'DIFFERS FROM'} "
                             f"provenance; {len(samples)} greedy samples"))  # fmt: skip

    evals = []
    if (run_dir / EVAL_LOG).exists():
        evals = [json.loads(x) for x in (run_dir / EVAL_LOG).read_text().splitlines() if x]
    return {
        "stage": "model", "run_dir": str(run_dir), "checkpoint": path.name,
        "passed": all(c["ok"] for c in checks), "checks": checks,
        "heldout": per, "unigram": uni, "weighted_ce": w_ce, "weighted_unigram_ce": w_uni,
        "eval_curve": [(e["consumed_valid_tokens"], e["weighted_ce"]) for e in evals],
        "samples": samples, "provenance": prov, "config": cfg.name,
    }  # fmt: skip


def render(res: dict[str, Any]) -> str:
    verdict = "PASS" if res["passed"] else "FAIL"
    lines = [
        f"# Gate `model`: {res['config']} — **{verdict}**", "",
        f"- Run `{res['run_dir']}`, checkpoint `{res['checkpoint']}`",
        "- Held-out rows are the first validation rows of each bucket (the same rows every "
        "evaluation); the unigram baseline is fitted on those rows (their empirical entropy).",
        "", "| check | result | detail |", "|---|---|---|",
    ]  # fmt: skip
    lines += [f"| {c['name']} | {'ok' if c['ok'] else '**FAIL**'} | {c['detail']} |"
              for c in res["checks"]]  # fmt: skip
    lines += ["", "## Held-out CE per bucket (nats/token)", "",
              "| bucket | model CE | unigram CE | tokens |", "|---|---:|---:|---:|"]  # fmt: skip
    for b in sorted(res["heldout"]):
        h, u = res["heldout"][b], res["unigram"][b]
        lines.append(f"| {b} | {h['ce']:.4f} | {u['ce']:.4f} | {h['tokens']:,} |")
    lines.append(f"| **weighted (phase ab)** | **{res['weighted_ce']:.4f}** | "
                 f"**{res['weighted_unigram_ce']:.4f}** | |")  # fmt: skip
    if res["eval_curve"]:
        lines += ["", "## Held-out CE during training", "", "| tokens | weighted CE |",
                  "|---:|---:|"]  # fmt: skip
        lines += [f"| {t / 1e6:,.1f}M | {ce:.4f} |" for t, ce in res["eval_curve"]]
    if res["samples"]:
        lines += ["", "## Greedy samples (reloaded model, own tokenizer)", ""]
        for s in res["samples"]:
            completion = s["completion"].replace("\n", " ⏎ ")
            lines += [f"- **{s['prompt']}**{completion}"]
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--stage", choices=("model",), required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer directory (default: the run config's); 'none' skips "
                         "generation, which then fails the gate")  # fmt: skip
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir)
    tok: str | None = args.tokenizer
    if tok is None:
        tok = ckpt.load(ckpt.latest_path(run_dir))[K.CONFIG].data.tokenizer_dir  # type: ignore[arg-type]
    elif tok == "none":
        tok = None
    res = gate_model(run_dir, pick_device(args.device), tok)
    if tok is None:
        res["checks"].append(
            _check("generates via own tokenizer", False, "skipped (--tokenizer none)")
        )
        res["passed"] = False
    (run_dir / "gate_model.json").write_text(json.dumps(res, indent=2, default=str))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(res))
    print(f"gate model: {'PASS' if res['passed'] else 'FAIL'} ({out})")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
