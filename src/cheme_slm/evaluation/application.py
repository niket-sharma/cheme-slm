"""F7-01 comparison: every system on the frozen test families, one report.

    uv run python -m cheme_slm.evaluation.application --config configs/comparison.yaml \
        --out reports/comparison.md

Rows (`configs/comparison.yaml` → ``systems``):

* **base**: the T1 pretraining checkpoint (latest in ``base_run_dir``), plain prompt
  ``Question: ...\\nAnswer:``, greedy, cut at the first blank line (the F5-01 harness).
* **sft**: the release bundle's SFT model on its own: direct-mode chat prompt, the question plus
  ``final_instruction``, bundle decoding defaults, no tools and no validation.
* **app_direct / app_grounded / app_calculate**: the full application service in each mode with
  the bare question (its own prompts, retrieval, tools, validation and fallbacks). Calculate gets
  no typed request, so the model must write the tool request itself. A structured decline
  (``infeasible``, ``missing_input``, ...) is graded as the matching label (`harness.ERROR_LABELS`).
* **tools_only**: oracle requests from the items' structured inputs, no model (`harness.ToolsOnly`).
* **references**: pinned Hugging Face models, evaluation only. Base references get the plain
  prompt; chat references get the same user text as ``sft`` through their own chat template.

``variants`` adds our other models (F8-02: ``t2``) as rows ``<id>_base``, ``<id>_sft`` and
``<id>_app_<mode>``, run exactly like the primary model's rows.

Also measured: retrieval recall (a title-query proxy over the index) and latency. Per-item rows
go to ``items_out``; the summary JSON (read by the release gate) to ``json_out``.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import random
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import zstandard

from cheme_slm.application import prompts as P
from cheme_slm.application.service import (
    AnswerRequest,
    ApplicationService,
    BundleBackend,
)
from cheme_slm.config import (
    OWN_SYSTEMS,
    ComparisonConfig,
    ReferenceModel,
    load_application_config,
)
from cheme_slm.config import load_comparison_config as load_cfg
from cheme_slm.contracts import CheckpointKeys as K
from cheme_slm.contracts import tokenizer_hash
from cheme_slm.evaluation import harness as H
from cheme_slm.evaluation.report import render
from cheme_slm.evaluation.schema import Item, load_items
from cheme_slm.inference.bundle import load_bundle
from cheme_slm.model import Decoder
from cheme_slm.posttrain.formatting import parse_assistant
from cheme_slm.posttrain.formatting import render as render_chat
from cheme_slm.posttrain.sft import answer_plain
from cheme_slm.retrieval.search import Retriever
from cheme_slm.tokenization.adapter import ChemeTokenizer
from cheme_slm.train import checkpoint as ckpt

# --- our models ----------------------------------------------------------------------------------


class ChemeBase:
    capability = "model"

    def __init__(
        self,
        run_dir: str,
        tokenizer_dir: str,
        max_new: int,
        device: torch.device,
        sid: str = "base",
    ):
        self.id = sid
        path = ckpt.latest_path(Path(run_dir))
        if path is None:
            raise SystemExit(f"no checkpoint under {run_dir}")
        state = ckpt.load(path, map_location="cpu")
        self.model = Decoder(state[K.CONFIG].model)
        self.model.load_state_dict(state[K.MODEL])
        self.model.to(device).eval()
        want = (state[K.PROVENANCE] or {}).get("tokenizer_sha256")
        if tokenizer_hash(tokenizer_dir) != want:
            raise SystemExit(f"{tokenizer_dir} does not match the base run's tokenizer hash")
        self.tok = ChemeTokenizer.load(Path(tokenizer_dir))
        self.max_new, self.device = max_new, device
        self.info = {"checkpoint": str(path), "updates": int(state[K.UPDATES])}

    def respond(self, item: Item) -> H.Response:
        return H.Response(
            answer_plain(self.model, self.tok, item.question, self.max_new, self.device)
        )


class ChemeSFT:
    """The SFT model alone: direct-mode prompt, no tools, no validation."""

    capability = "model"

    def __init__(self, backend: BundleBackend, instruction: str, max_new: int, sid: str = "sft"):
        self.id = sid
        self.backend, self.instruction, self.max_new = backend, instruction, max_new

    def respond(self, item: Item) -> H.Response:
        tmpl = self.backend.chat_template
        msgs = P.direct_messages(tmpl, f"{item.question}\n\n{self.instruction}")
        ids = render_chat(self.backend.tokenizer, msgs, add_generation_prompt=True).ids
        g = self.backend.generate(ids, self.max_new)
        turn = parse_assistant(g.text)
        if "content" not in turn:  # a tool call: not executed outside calculate mode
            return H.Response("", {"tool_call_in_direct": True, "raw": g.text})
        return H.Response(turn["content"], {"completion_tokens": g.completion_tokens})


class App:
    capability = "system"

    def __init__(self, service: ApplicationService, mode: str, sid: str | None = None):
        self.id = sid or f"app_{mode}"
        self.service, self.mode = service, mode

    def respond(self, item: Item) -> H.Response:
        r = self.service.answer(AnswerRequest(mode=self.mode, question=item.question))
        tr = r.tool_results[0] if r.tool_results else None
        meta = {
            "validation_status": r.validation_status,
            "error_code": r.error_code,
            "fallback": r.fallback,
            "citations": list(r.citations),
            "tool_ran": tr is not None,
            "tool_status": tr.status if tr else None,
            "usage": r.usage,
            "model_output": r.model_output[:400],
        }
        return H.Response(H.app_response_text(r), meta)


# --- reference models ----------------------------------------------------------------------------


class HFReference:
    capability = "model"

    def __init__(self, ref: ReferenceModel, instruction: str, max_new: int, device: torch.device):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.id, self.ref = ref.id, ref
        self.tok = AutoTokenizer.from_pretrained(ref.repo, revision=ref.revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            ref.repo, revision=ref.revision, dtype=torch.float32
        ).to(device)
        self.model.eval()
        self.instruction, self.max_new, self.device = instruction, max_new, device

    @torch.no_grad()
    def respond(self, item: Item) -> H.Response:
        if self.ref.kind == "base":
            prompt = f"Question: {item.question}\nAnswer:"
            ids = self.tok(prompt, return_tensors="pt").input_ids
        else:
            msgs = [{"role": "user", "content": f"{item.question}\n\n{self.instruction}"}]
            kw = {}
            if self.ref.enable_thinking is not None:
                kw["enable_thinking"] = self.ref.enable_thinking
            text = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, **kw
            )
            ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids
        ids = ids.to(self.device)
        out = self.model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            do_sample=False,
            max_new_tokens=self.max_new,
            pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
        )
        new = out[0, ids.shape[1] :]
        text = self.tok.decode(new, skip_special_tokens=True)
        if "</think>" in text:
            text = text.split("</think>", 1)[1]
        if self.ref.kind == "base":
            text = text.split("\n\n")[0]
        return H.Response(text.strip(), {"completion_tokens": int(new.shape[0])})


# --- retrieval recall ----------------------------------------------------------------------------


def retrieval_recall(retriever: Retriever, cfg: ComparisonConfig) -> dict[str, Any]:
    rc = cfg.retrieval_recall
    titles: list[str] = []
    with open(rc.source, "rb") as fh:
        reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), "utf-8")
        for line in reader:
            d = json.loads(line)
            t = (d.get("meta") or {}).get("title")
            if t:
                titles.append(t)
    rng = random.Random(rc.seed)
    sample = rng.sample(sorted(set(titles)), min(rc.queries, len(set(titles))))
    hits = empty = 0
    misses: list[str] = []
    for t in sample:
        got = retriever.search(rc.query_template.format(title=t))
        if not got:
            empty += 1
        if any(p.title == t for p in got):
            hits += 1
        elif len(misses) < 5:
            misses.append(t)
    return {
        "queries": len(sample),
        "hits": hits,
        "no_result": empty,
        "k": retriever.top_k,
        "recall": hits / len(sample) if sample else None,
        "example_misses": misses,
    }


# --- driver --------------------------------------------------------------------------------------


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def split_system(sid: str, cfg: ComparisonConfig) -> tuple[str, str]:
    """``(variant id, system)`` for a row name; the primary model's variant id is ``""``."""
    for v in cfg.variants:
        if sid.startswith(f"{v.id}_") and sid.removeprefix(f"{v.id}_") in OWN_SYSTEMS:
            return v.id, sid.removeprefix(f"{v.id}_")
    return "", sid


def run(cfg: ComparisonConfig, device: torch.device, only: Sequence[str] | None = None) -> dict:
    items = load_items(Path(cfg.suite) / f"{cfg.split}.jsonl")

    def load_service(application: str) -> ApplicationService:
        app_cfg = load_application_config(application)
        backend = BundleBackend(load_bundle(app_cfg.bundle, device=str(device)))
        return ApplicationService.from_config(app_cfg, device=str(device), backend=backend)

    # Every bundle is loaded and checksummed up front: a missing one fails before the long run.
    run_dirs = {"": cfg.base_run_dir} | {v.id: v.base_run_dir for v in cfg.variants}
    services = {"": load_service(cfg.application)}
    services |= {v.id: load_service(v.application) for v in cfg.variants}
    retriever = services[""].retriever
    refs = {r.id: r for r in cfg.references}
    systems = [s for s in cfg.systems if not only or s in only]

    all_rows: list[dict] = []
    summaries: dict[str, Any] = {}
    info: dict[str, Any] = {}
    for sid in systems:
        print(f"[{sid}] {len(items)} items ...", flush=True)
        t0 = time.time()
        vid, kind = split_system(sid, cfg)
        service = services[vid]
        backend = service.backend
        if kind == "base":
            sys_: Any = ChemeBase(
                run_dirs[vid], cfg.base_tokenizer, cfg.max_new_tokens, device, sid
            )
            info[sid] = sys_.info
        elif kind == "sft":
            sys_ = ChemeSFT(backend, cfg.final_instruction, cfg.max_new_tokens, sid)
            info[sid] = {"model_version": backend.model_version}
        elif kind.startswith("app_"):
            sys_ = App(service, kind.removeprefix("app_"), sid)
            info[sid] = {
                "model_version": backend.model_version,
                "retrieval": service.retriever.version if service.retriever else None,
            }
        elif sid == "tools_only":
            sys_ = H.ToolsOnly()
            info[sid] = {"adapters": sorted(H.ADAPTERS)}
        else:
            r = refs[sid]
            sys_ = HFReference(r, cfg.final_instruction, cfg.reference_max_new_tokens, device)
            info[sid] = {
                "repo": r.repo,
                "revision": r.revision,
                "kind": r.kind,
                "license": r.license,
            }
        rows = H.run_system(sys_, items)
        s = H.summarize(rows, reps=cfg.bootstrap_reps, seed=cfg.bootstrap_seed, ci=cfg.ci)
        s["capability"] = sys_.capability
        if kind == "app_calculate":
            s["calculate"] = H.calculate_stats(rows)
        if kind == "app_grounded":
            s["grounded"] = H.grounded_stats(rows)
        if sid == "tools_only":
            s["covered"] = sum(bool(r["meta"].get("covered")) for r in rows)
        s["wall_s"] = round(time.time() - t0, 1)
        summaries[sid] = s
        all_rows += rows
        print(f"[{sid}] {s['correct']}/{s['n']} in {s['wall_s']} s", flush=True)
        if isinstance(sys_, HFReference | ChemeBase):
            del sys_
            if device.type == "cuda":
                torch.cuda.empty_cache()

    recall = retrieval_recall(retriever, cfg) if retriever else None
    n_reviewed = sum(it.reviewed for it in items)
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "device": str(device),
        "suite": {
            "path": cfg.suite,
            "split": cfg.split,
            "items": len(items),
            "families": len({it.family for it in items}),
            "numeric": sum(it.answer.__class__.__name__ == "NumericAnswer" for it in items),
            "reviewed": n_reviewed,
        },
        "config": dataclasses.asdict(cfg),
        "systems": summaries,
        "system_info": info,
        "retrieval_recall": recall,
        "rows": all_rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/comparison.yaml")
    ap.add_argument("--out", default="reports/comparison.md")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--only", nargs="*", help="run a subset of systems (debugging; not a report)")
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config)
    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(dev)
    result = run(cfg, device, args.only)
    rows = result.pop("rows")
    Path(cfg.items_out).parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.items_out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if args.only:
        print(json.dumps({k: (v["correct"], v["n"]) for k, v in result["systems"].items()}))
        print("subset run: report not written")
        return 0
    Path(cfg.json_out).write_text(json.dumps(result, indent=2) + "\n")
    Path(args.out).write_text(render(result, rows, cfg.failure_examples))
    print(f"wrote {args.out}, {cfg.json_out}, {cfg.items_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
