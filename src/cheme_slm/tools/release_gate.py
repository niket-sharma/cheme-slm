"""Release gates (fast plan §4.4): `model` (G-A, F4-02), `assistant` (G-B, F7-01) and
`scale` (G-C, F8-01).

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

Gate `scale` runs every `model` check on the T2 run and adds one: T2's held-out CE is below
T1's on every bucket, on the same validation rows (T1's numbers come from
``<ref-run-dir>/gate_model.json``, so gate `model` must have run on T1 first).

    uv run python -m cheme_slm.tools.release_gate --stage scale --run-dir runs/t2 \
        --out reports/t2.md

    uv run python -m cheme_slm.tools.release_gate --stage assistant \
        --run-dir runs/t1 --out reports/release.json

Gate `assistant` passes only if all of these hold:
- the base run passed gate `model` (`<run-dir>/gate_model.json`);
- the four demo paths work through the real application service (`examples/streams.json`):
  direct answers without error; grounded cites a chunk id that exists in the index and passes
  the citation/support checks; calculate (typed mixer request) matches the expected outlet with
  balance residual <= 1e-9 relative; the invalid request returns the structured error
  ``infeasible``;
- `reports/comparison.json` has every required row (base, SFT, each application mode,
  tools-only, the pinned references) with denominators equal to the suite size.

The result also lists what keeps the release **provisional** (unreviewed benchmark items,
licenses not signed off). Those are human decisions and do not fail the gate; publishing is a
separate decision either way. Output: JSON at ``--out``.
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


# --- gate `scale` (G-C, F8-01) ----------------------------------------------------------------


def scale_check(t2: dict[str, Any], t1: dict[str, Any], t1_rows: int, t2_rows: int) -> dict:
    """T2 held-out CE below T1 on every bucket, on the same rows."""
    worse = [b for b in t1 if b not in t2 or not t2[b]["ce"] < t1[b]["ce"]]
    same_rows = t1_rows == t2_rows and all(
        b in t2 and t2[b]["tokens"] == t1[b]["tokens"] for b in t1
    )
    detail = ", ".join(f"{b} {t2[b]['ce']:.3f} vs {t1[b]['ce']:.3f}" for b in sorted(t1) if b in t2)
    if not same_rows:
        detail += "; held-out rows differ from T1's"
    return _check(
        "T2 below T1 on every bucket",
        not worse and same_rows,
        detail + (f"; not below T1: {worse}" if worse else ""),
    )


def gate_scale(
    run_dir: Path, device: torch.device, tokenizer: str | None, ref_run_dir: Path
) -> dict[str, Any]:
    res = gate_model(run_dir, device, tokenizer)
    ref = ref_run_dir / "gate_model.json"
    if not ref.exists():
        res["checks"].append(_check("T2 below T1 on every bucket", False, f"{ref} missing"))
    else:
        t1 = json.loads(ref.read_text())
        rows_t1 = sum(v["tokens"] for v in t1["heldout"].values())
        rows_t2 = sum(v["tokens"] for v in res["heldout"].values())
        res["checks"].append(scale_check(res["heldout"], t1["heldout"], rows_t1, rows_t2))
        res["reference"] = {"run_dir": str(ref_run_dir), "heldout": t1["heldout"]}
    res["stage"] = "scale"
    res["passed"] = all(c["ok"] for c in res["checks"])
    return res


# --- gate `assistant` (G-B, F7-01) ---------------------------------------------------------------

REQUIRED_ROWS = ("base", "sft", "app_direct", "app_grounded", "app_calculate", "tools_only")
RESIDUAL_MAX = 1e-9


def gate_assistant(
    run_dir: Path,
    service: Any,
    examples: dict[str, Any],
    comparison: Path,
    references: tuple[str, ...],
    licenses: Path,
) -> dict[str, Any]:
    from cheme_slm.application.cli import check_expectation
    from cheme_slm.application.service import AnswerRequest

    checks: list[dict[str, Any]] = []
    gm = run_dir / "gate_model.json"
    passed_model = gm.exists() and bool(json.loads(gm.read_text()).get("passed"))
    checks.append(_check("model gate passed", passed_model, str(gm)))

    demos = examples["demos"]
    demo_out: dict[str, Any] = {}

    def ask(mode: str, d: dict[str, Any], typed: bool = False, name: str = "") -> Any:
        r = service.answer(
            AnswerRequest(
                mode=mode, question=d["question"], request=d.get("request") if typed else None
            )
        )
        demo_out[name or mode] = {
            "question": d["question"],
            "answer": r.answer,
            "validation_status": r.validation_status,
            "error_code": r.error_code,
            "citations": list(r.citations),
            "fallback": r.fallback,
            "model_version": r.model_version,
        }
        return r

    r = ask("direct", demos["direct"])
    checks.append(
        _check(
            "demo direct",
            r.error_code is None
            and bool(r.answer.strip())
            and r.finish_reason in ("stop", "length"),
            f"status {r.validation_status}, {len(r.answer)} chars",
        )
    )

    r = ask("grounded", demos["grounded"])
    ids = {c.chunk_id for c in service.retriever.index.chunks} if service.retriever else set()
    real = bool(r.citations) and all(c in ids for c in r.citations)
    checks.append(
        _check(
            "demo grounded with a real citation",
            r.validation_status == "ok" and real,
            f"status {r.validation_status}, citations {list(r.citations)}",
        )
    )

    mixer = demos["mixer"]
    r = ask("calculate", mixer, typed=True, name="calculate_mixer")
    problems = check_expectation(r, mixer["expect"])
    res = r.tool_results[0].value.get("max_relative_residual") if r.tool_results else None
    checks.append(
        _check(
            "demo calculate (balance residual <= 1e-9)",
            not problems and res is not None and res <= RESIDUAL_MAX,
            f"residual {res}; " + ("; ".join(problems) or "value and unit match"),
        )
    )

    bad = demos["invalid"]
    r = ask("calculate", bad, typed=True, name="calculate_invalid")
    want = bad["expect"]["error_code"]
    checks.append(
        _check(
            "demo invalid request -> structured error",
            r.error_code == want and r.validation_status != "ok",
            f"error_code {r.error_code!r} (want {want!r})",
        )
    )

    table: dict[str, Any] = {}
    if comparison.exists():
        comp = json.loads(comparison.read_text())
        n = comp["suite"]["items"]
        need = (*REQUIRED_ROWS, *references)
        rows = comp["systems"]
        missing = [s for s in need if s not in rows]
        short = [s for s in need if s in rows and rows[s]["n"] != n]
        table = {s: f"{rows[s]['correct']}/{rows[s]['n']}" for s in rows}
        checks.append(
            _check(
                "comparison table with denominators",
                not missing and not short,
                f"{len(rows)} rows on {n} items; missing {missing}, wrong n {short}",
            )
        )
        reviewed, total = comp["suite"]["reviewed"], n
    else:
        checks.append(_check("comparison table with denominators", False, f"{comparison} missing"))
        reviewed, total = 0, 0

    provisional = []
    if reviewed < total:
        provisional.append(f"{total - reviewed}/{total} test items not human-reviewed (F1-03)")
    if licenses.exists() and "awaiting" in licenses.read_text().lower():
        provisional.append("data licenses not signed off (DATA_LICENSES.md)")
    return {
        "stage": "assistant",
        "run_dir": str(run_dir),
        "passed": all(c["ok"] for c in checks),
        "provisional": provisional,
        "checks": checks,
        "demos": demo_out,
        "comparison": table,
        "publishing": "separate decision; nothing published",
    }


def render(res: dict[str, Any]) -> str:
    verdict = "PASS" if res["passed"] else "FAIL"
    lines = [
        f"# Gate `{res['stage']}`: {res['config']} — **{verdict}**", "",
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
    ap.add_argument("--stage", choices=("model", "assistant", "scale"), required=True)
    ap.add_argument("--ref-run-dir", default="runs/t1", help="scale: the T1 run to beat")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer directory (default: the run config's); 'none' skips "
                         "generation, which then fails the gate")  # fmt: skip
    ap.add_argument("--application", default="configs/application.yaml")
    ap.add_argument("--comparison", default="configs/comparison.yaml")
    ap.add_argument("--examples", default="examples/streams.json")
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir)
    if args.stage == "assistant":
        return main_assistant(args, run_dir)
    tok: str | None = args.tokenizer
    if tok is None:
        tok = ckpt.load(ckpt.latest_path(run_dir))[K.CONFIG].data.tokenizer_dir  # type: ignore[arg-type]
    elif tok == "none":
        tok = None
    if args.stage == "scale":
        res = gate_scale(run_dir, pick_device(args.device), tok, Path(args.ref_run_dir))
    else:
        res = gate_model(run_dir, pick_device(args.device), tok)
    if tok is None:
        res["checks"].append(
            _check("generates via own tokenizer", False, "skipped (--tokenizer none)")
        )
        res["passed"] = False
    (run_dir / f"gate_{args.stage}.json").write_text(json.dumps(res, indent=2, default=str))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(res))
    print(f"gate {args.stage}: {'PASS' if res['passed'] else 'FAIL'} ({out})")
    return 0 if res["passed"] else 1


def main_assistant(args: argparse.Namespace, run_dir: Path) -> int:
    from cheme_slm.application.service import ApplicationService
    from cheme_slm.config import load_application_config, load_comparison_config

    device = pick_device(args.device)
    service = ApplicationService.from_config(
        load_application_config(args.application), device=str(device)
    )
    ccfg = load_comparison_config(args.comparison)
    res = gate_assistant(
        run_dir,
        service,
        json.loads(Path(args.examples).read_text()),
        Path(ccfg.json_out),
        tuple(r.id for r in ccfg.references),
        Path("DATA_LICENSES.md"),
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    verdict = "PASS" if res["passed"] else "FAIL"
    extra = f" (provisional: {'; '.join(res['provisional'])})" if res["provisional"] else ""
    for c in res["checks"]:
        print(f"  {'ok  ' if c['ok'] else 'FAIL'} {c['name']}: {c['detail']}")
    print(f"gate assistant: {verdict}{extra} ({out})")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
