"""Supervised fine-tuning (F5-01): ``uv run python -m cheme_slm.posttrain.sft --config ...``.

Full fine-tune of the pretrained T1 checkpoint on the `build_sft` conversations, reusing the
pretraining `Trainer` (token-normalized accumulation, atomic checkpoints, exact resume). The
base checkpoint is only read, never written.

* **Packing:** conversations are rendered in `cheme-chat-v1` and packed whole (never split)
  into rows of ``seq_len + 1`` tokens, padded with ``<|pad|>``. A conversation longer than a row
  is dropped and counted. Each epoch reshuffles with ``seed + epoch``.
* **Loss:** only assistant tokens, their ``<|im_end|>`` and the closing EOS are targets
  (`formatting.render`); the update is normalized by those target tokens.
* **Report** (`sft.report`): data counts, SFT validation loss and pretraining held-out CE for
  base vs SFT (language-loss regression), and the dev benchmark for base vs SFT.

The base model has never seen the chat format, so on the dev benchmark it is prompted as plain
text (``Question: ...\\nAnswer:``); the SFT model is prompted in calculate mode and its tool
calls are executed by the allowlisted tools.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cheme_slm.application.tools import run_tool
from cheme_slm.config import Config, load_config
from cheme_slm.contracts import IGNORE_INDEX
from cheme_slm.contracts import CheckpointKeys as K
from cheme_slm.contracts import tokenizer_hash as dir_hash
from cheme_slm.evaluation.graders import grade
from cheme_slm.evaluation.schema import load_items
from cheme_slm.inference.generate import GenerationConfig, generate
from cheme_slm.model import Decoder
from cheme_slm.posttrain.build_sft import SYSTEM
from cheme_slm.posttrain.formatting import (
    CHAT_FORMAT_VERSION,
    IM_END,
    Rendered,
    dump_json,
    parse_assistant,
    render,
)
from cheme_slm.train import checkpoint as ckpt
from cheme_slm.train.cli import pick_device, provenance, resolve_budget, shard_loader
from cheme_slm.train.evaluate import evaluate_buckets, weighted_ce
from cheme_slm.train.loop import Trainer

LOADER_VERSION = 1


def load_conversations(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def render_all(tok, rows: list[dict[str, Any]], seq_len: int) -> tuple[list[Rendered], int]:
    """Rendered conversations that fit in one row, and how many were too long."""
    out, dropped = [], 0
    for r in rows:
        rd = render(tok, r["messages"])
        if len(rd.ids) > seq_len + 1:
            dropped += 1
            continue
        out.append(rd)
    return out, dropped


def pack(
    examples: list[Rendered], seq_len: int, pad_id: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Greedy whole-example packing into rows of ``seq_len + 1`` tokens (in the given order)."""
    rows: list[tuple[np.ndarray, np.ndarray]] = []
    ids: list[int] = []
    mask: list[bool] = []

    def flush() -> None:
        if not ids:
            return
        n = seq_len + 1 - len(ids)
        rows.append(
            (
                np.asarray(ids + [pad_id] * n, dtype=np.int64),
                np.asarray(mask + [False] * n, dtype=bool),
            )
        )
        ids.clear()
        mask.clear()

    for ex in examples:
        if len(ex.ids) > seq_len + 1:
            raise ValueError("example longer than a row")
        if len(ids) + len(ex.ids) > seq_len + 1:
            flush()
        ids.extend(ex.ids)
        mask.extend(ex.mask)
    flush()
    return rows


def rows_to_batch(
    rows: list[tuple[np.ndarray, np.ndarray]], first_id: int
) -> dict[str, torch.Tensor]:
    tok = np.stack([r[0] for r in rows])
    msk = np.stack([r[1] for r in rows])
    x = torch.from_numpy(tok[:, :-1].copy())
    y = torch.from_numpy(tok[:, 1:].copy())
    valid = torch.from_numpy(msk[:, 1:].copy())
    y = torch.where(valid, y, torch.full_like(y, IGNORE_INDEX))
    ids = torch.arange(first_id, first_id + len(rows), dtype=torch.int64)
    return {"input_ids": x, "targets": y, "valid_mask": valid, "sample_ids": ids}


class SFTLoader:
    """Epoch-shuffled packed rows; `state_dict` restores the exact next row."""

    def __init__(
        self, examples: list[Rendered], seq_len: int, micro_batch_size: int, seed: int, pad_id: int
    ):
        if not examples:
            raise ValueError("no SFT examples")
        self.examples, self.seq_len, self.mb = examples, seq_len, micro_batch_size
        self.seed, self.pad_id = seed, pad_id
        self.epoch, self.row, self.next_sample_id = 0, 0, 0
        self._rows = self._pack_epoch(0)

    def _pack_epoch(self, epoch: int) -> list[tuple[np.ndarray, np.ndarray]]:
        order = list(range(len(self.examples)))
        random.Random(self.seed + epoch).shuffle(order)
        return pack([self.examples[i] for i in order], self.seq_len, self.pad_id)

    @property
    def rows_per_epoch(self) -> int:
        return len(self._rows)

    def target_tokens_per_epoch(self) -> int:
        return sum(int(m[1:].sum()) for _, m in self._rows)

    def next_batch(self, phase: str = "ab") -> dict[str, torch.Tensor]:
        rows = []
        while len(rows) < self.mb:
            if self.row >= len(self._rows):
                self.epoch += 1
                self.row = 0
                self._rows = self._pack_epoch(self.epoch)
            rows.append(self._rows[self.row])
            self.row += 1
        b = rows_to_batch(rows, self.next_sample_id)
        self.next_sample_id += len(rows)
        return b

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": LOADER_VERSION,
            "epoch": self.epoch,
            "row": self.row,
            "next_sample_id": self.next_sample_id,
            "n_examples": len(self.examples),
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        if st["version"] != LOADER_VERSION or st["n_examples"] != len(self.examples):
            raise ValueError("SFT loader state does not match this data")
        self.epoch, self.row, self.next_sample_id = st["epoch"], st["row"], st["next_sample_id"]
        self._rows = self._pack_epoch(self.epoch)


@torch.no_grad()
def target_ce(
    model: Decoder,
    examples: list[Rendered],
    seq_len: int,
    pad_id: int,
    micro_batch_size: int,
    device: torch.device,
) -> float:
    """Mean CE over assistant target tokens (fixed packing order, no shuffle)."""
    from cheme_slm.model.loss import lm_loss_sums

    was = model.training
    model.eval()
    rows = pack(examples, seq_len, pad_id)
    ce, n = 0.0, 0
    try:
        for s in range(0, len(rows), micro_batch_size):
            b = rows_to_batch(rows[s : s + micro_batch_size], s)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h, _ = model.hidden_states(b["input_ids"].to(device))
            sums = lm_loss_sums(h, model.output_weight, b["targets"].to(device), z_coef=0.0)
            ce += float(sums.ce_sum)
            n += sums.n_valid
    finally:
        model.train(was)
    return ce / max(n, 1)


# --- dev benchmark -------------------------------------------------------------------------------


def _gen(
    model: Decoder, tok, ids: list[int], stop_id: int, max_new: int, device: torch.device
) -> list[int]:
    room = model.cfg.max_seq_len - len(ids)
    if room <= 0:
        return []
    x = torch.tensor([ids], device=device)
    new = generate(model, x, GenerationConfig(min(max_new, room), eos_id=stop_id))[0].tolist()
    return new[: new.index(stop_id) + 1] if stop_id in new else new


def answer_chat(
    model: Decoder, tok, question: str, mode: str, max_new: int, device: torch.device
) -> dict[str, Any]:
    """One application-style turn: optional tool call -> tool -> final answer."""
    im_end = tok.special_id(IM_END)
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM[mode]},
        {"role": "user", "content": question},
    ]
    out: dict[str, Any] = {
        "tool_call": None,
        "tool_result": None,
        "invalid_call": False,
        "mode_violation": False,
    }
    for _ in range(2):
        prompt = render(tok, msgs, add_generation_prompt=True).ids
        text = tok.decode(_gen(model, tok, prompt, im_end, max_new, device))
        turn = parse_assistant(text)
        if "tool_call_error" in turn:
            out["invalid_call"] = True
            out["final"] = text
            return out
        if "tool_call" in turn and mode != "calculate":
            # Tools run only in calculate mode (the user picks the mode); a call elsewhere is
            # a mode violation and is not executed.
            out["tool_call"], out["mode_violation"], out["final"] = turn["tool_call"], True, ""
            return out
        if "tool_call" in turn and out["tool_call"] is None:
            res = run_tool(turn["tool_call"])
            out["tool_call"], out["tool_result"] = turn["tool_call"], res
            msgs += [
                {"role": "assistant", "tool_call": turn["tool_call"]},
                {"role": "tool", "content": dump_json(res)},
            ]
            continue
        out["final"] = turn.get("content", text)
        return out
    out["final"] = ""
    return out


def answer_plain(model: Decoder, tok, question: str, max_new: int, device: torch.device) -> str:
    ids = tok.encode(f"Question: {question}\nAnswer:")
    text = tok.decode(_gen(model, tok, ids, tok.eos_id, max_new, device))
    return text.split("\n\n")[0].replace("<|endoftext|>", "").strip()


def dev_benchmark(
    model: Decoder, tok, path: Path, style: str, max_new: int, device: torch.device
) -> dict[str, Any]:
    items = load_items(path)
    rows = []
    for it in items:
        if style == "plain":
            res: dict[str, Any] = {"final": answer_plain(model, tok, it.question, max_new, device)}
        else:
            res = answer_chat(model, tok, it.question, style, max_new, device)
        g = grade(it, res["final"])
        rows.append(
            {"id": it.id, "family": it.family, "correct": g.correct, "reason": g.reason, **res}
        )
    n = len(rows)
    calls = [r for r in rows if r.get("tool_call")]
    return {
        "style": style,
        "n": n,
        "correct": sum(r["correct"] for r in rows),
        "tool_calls": len(calls),
        "tool_calls_ok": sum(
            r["tool_result"] is not None and "error" not in r["tool_result"] for r in calls
        ),
        "invalid_calls": sum(bool(r.get("invalid_call")) for r in rows),
        "mode_violations": sum(bool(r.get("mode_violation")) for r in rows),
        "rows": rows,
    }


# --- driver --------------------------------------------------------------------------------------


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(
    cfg: Config,
    config_path: Path,
    device: torch.device,
    budget: Path,
    max_updates: int | None,
    eval_only: bool = False,
) -> int:
    from cheme_slm.tokenization.adapter import ChemeTokenizer

    if cfg.sft is None or cfg.eval is None:
        raise SystemExit("config needs `sft:` and `eval:` sections")
    s, ev = cfg.sft, cfg.eval
    run_dir, data_dir = Path(s.run_dir), Path(s.data_dir)
    tok = ChemeTokenizer.load(cfg.data.tokenizer_dir)
    base_state = ckpt.load(Path(s.base_checkpoint), map_location="cpu")
    if base_state[K.PROVENANCE].get("tokenizer_sha256") != dir_hash(cfg.data.tokenizer_dir):
        raise SystemExit("base checkpoint was trained with a different tokenizer")
    if base_state[K.CONFIG].model != cfg.model:
        raise SystemExit("sft model config differs from the base checkpoint's")
    manifest = json.loads((data_dir / "manifest.json").read_text())
    if manifest["format"] != CHAT_FORMAT_VERSION:
        raise SystemExit(f"data format {manifest['format']} != {CHAT_FORMAT_VERSION}")

    seq = cfg.batch.seq_len
    train_rows = load_conversations(data_dir / "train.jsonl")
    val_rows = load_conversations(data_dir / "val.jsonl")
    train_ex, drop_tr = render_all(tok, train_rows, seq)
    val_ex, drop_va = render_all(tok, val_rows, seq)

    limits = resolve_budget(cfg, budget)
    if max_updates is not None:
        limits.max_updates = max_updates
    torch.manual_seed(cfg.run.seed)
    model = Decoder(cfg.model)
    model.load_state_dict(base_state[K.MODEL])
    del base_state
    loader = SFTLoader(train_ex, seq, cfg.batch.micro_batch_size or 1, cfg.run.seed, tok.pad_id)
    prov = provenance(config_path, cfg) | {
        "base_checkpoint": s.base_checkpoint,
        "sft_train_sha256": _sha(data_dir / "train.jsonl"),
        "sft_val_sha256": _sha(data_dir / "val.jsonl"),
        "chat_format": CHAT_FORMAT_VERSION,
    }
    trainer = Trainer(
        cfg,
        model,
        loader,
        device=device,
        run_dir=run_dir,
        provenance=prov,
        limits=limits,
        chunk_size=cfg.batch.loss_chunk_size,
    )
    mb_eval = ev.micro_batch_size

    def pre_ce(m: Decoder) -> dict[str, Any]:
        per = evaluate_buckets(
            m,
            shard_loader(cfg, "val", mb_eval),
            ev.rows_per_bucket,
            mb_eval,
            device,
            chunk_size=ev.loss_chunk_size,
        )
        return {"buckets": per, "weighted": weighted_ce(per, cfg.data.mixture["ab"])}

    base_path = run_dir / "base_metrics.json"
    latest = ckpt.latest_path(run_dir)
    if latest is not None:
        trainer.load_checkpoint(ckpt.load(latest, map_location=str(device)))
        print(f"resumed from {latest} at update {trainer.state.updates}")
    elif not base_path.exists():
        run_dir.mkdir(parents=True, exist_ok=True)
        model.to(device)
        t0 = time.time()
        base = {
            "sft_val_ce": target_ce(model, val_ex, seq, tok.pad_id, mb_eval, device),
            "pretrain_heldout": pre_ce(model),
            "dev_plain": dev_benchmark(
                model, tok, Path(s.dev_benchmark), "plain", s.max_new_tokens, device
            ),
        }
        base_path.write_text(json.dumps(base, indent=2, default=str))
        print(f"base metrics in {time.time() - t0:.0f}s: SFT val CE {base['sft_val_ce']:.4f}")

    def hook(tr: Trainer) -> None:
        ce = target_ce(tr.model, val_ex, seq, tok.pad_id, mb_eval, device)
        with open(run_dir / "eval.jsonl", "a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "updates": tr.state.updates,
                        "epoch": loader.epoch,
                        "consumed_valid_tokens": tr.state.consumed_valid_tokens,
                        "sft_val_ce": ce,
                    }
                )
                + "\n"
            )
        print(f"eval @ update {tr.state.updates}: SFT val CE {ce:.4f}", flush=True)

    trainer.on_eval = hook
    if eval_only:
        if latest is None:
            raise SystemExit(f"--eval-only: no checkpoint under {run_dir}")
        reason = "eval_only"
    else:
        reason = trainer.train()
        print(f"stopped: {reason} after {trainer.state.updates} updates")
        if reason != "total_tokens":
            return 0
    if trainer.state.consumed_valid_tokens < cfg.schedule.total_tokens:
        raise SystemExit("the SFT run is not complete; resume it before evaluating")
    model.to(device)

    base = json.loads(base_path.read_text())
    after = {
        "sft_val_ce": target_ce(model, val_ex, seq, tok.pad_id, mb_eval, device),
        "pretrain_heldout": pre_ce(model),
        "dev_calculate": dev_benchmark(
            model, tok, Path(s.dev_benchmark), "calculate", s.max_new_tokens, device
        ),
        "dev_direct": dev_benchmark(
            model, tok, Path(s.dev_benchmark), "direct", s.max_new_tokens, device
        ),
    }
    data = {
        "manifest": manifest,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "dropped_too_long": drop_tr + drop_va,
        "rows_per_epoch": loader.rows_per_epoch,
        "target_tokens_per_epoch": loader.target_tokens_per_epoch(),
        "updates": trainer.state.updates,
        "consumed_valid_tokens": trainer.state.consumed_valid_tokens,
    }
    (run_dir / "sft_metrics.json").write_text(
        json.dumps({"data": data, "base": base, "sft": after}, indent=2, default=str)
    )
    report = Path(s.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_report(cfg, data, base, after))
    print(f"report: {report}")
    return 0


def _dev_line(d: dict[str, Any]) -> str:
    if d["style"] == "plain":
        return f"| plain | {d['correct']} / {d['n']} | n/a | n/a |"
    if d["style"] == "calculate":
        calls = f"{d['tool_calls']} ({d['tool_calls_ok']} ran without error)"
    else:
        calls = f"{d['tool_calls']} (not executed: mode violation)"
    return f"| {d['style']} | {d['correct']} / {d['n']} | {calls} | {d['invalid_calls']} |"


def render_report(cfg: Config, data: dict, base: dict, sft: dict) -> str:
    m = data["manifest"]
    tr = m["files"]["train"]
    epochs = data["consumed_valid_tokens"] / max(data["target_tokens_per_epoch"], 1)
    lines = [
        f"# SFT: {cfg.name} (F5-01)",
        "",
        f"- Base checkpoint `{cfg.sft.base_checkpoint}` (unchanged); chat format "  # type: ignore[union-attr]
        f"`{m['format']}`; loss on assistant tokens + EOS only",
        f"- Data: {data['train_rows']} train / {data['val_rows']} val conversations; "
        f"{data['dropped_too_long']} dropped as longer than one row; "
        f"{data['target_tokens_per_epoch']:,} target tokens per epoch in "
        f"{data['rows_per_epoch']} packed rows",
        f"- Training: {data['updates']} updates, {data['consumed_valid_tokens']:,} target tokens "
        f"(≈{epochs:.1f} epochs); peak LR {cfg.schedule.peak_lr:g}",
        f"- Seed drafts: {m['seed_rows']} agent-drafted conversations, "
        f"{m['seed_rows_reviewed']} reviewed by a human (**review pending**)",
        "",
        "## Train data by category",
        "",
        "| category | rows |",
        "|---|---:|",
        *[f"| {c} | {n} |" for c, n in tr["by_category"].items()],
        "",
        "## Losses (nats/token)",
        "",
        "| metric | base | SFT |",
        "|---|---:|---:|",
        f"| SFT validation CE (assistant tokens) | {base['sft_val_ce']:.4f} | "
        f"{sft['sft_val_ce']:.4f} |",
        f"| Pretraining held-out CE, weighted | {base['pretrain_heldout']['weighted']:.4f} | "
        f"{sft['pretrain_heldout']['weighted']:.4f} |",
    ]
    for b in sorted(base["pretrain_heldout"]["buckets"]):
        lines.append(
            f"| … {b} | {base['pretrain_heldout']['buckets'][b]['ce']:.4f} | "
            f"{sft['pretrain_heldout']['buckets'][b]['ce']:.4f} |"
        )
    lines += [
        "",
        "## Dev benchmark (evaluation/cheme/dev.jsonl)",
        "",
        "Base: plain `Question/Answer` prompt (it has never seen the chat format). SFT: chat "
        "prompt in calculate mode (tool calls executed by the allowlisted tools) and in direct "
        "mode (no tools). Dev items share families with some SFT calculation templates, so this "
        "is in-distribution for those families; test families are excluded from SFT data.",
        "",
        "| model / prompt | correct | tool calls | invalid calls |",
        "|---|---:|---:|---:|",
        _dev_line(base["dev_plain"]).replace("| plain", "| base / plain"),
        _dev_line(sft["dev_calculate"]).replace("| calculate", "| SFT / calculate"),
        _dev_line(sft["dev_direct"]).replace("| direct", "| SFT / direct"),
        "",
        "### Per item (SFT, calculate mode)",
        "",
        "| item | family | correct | grader | tool call |",
        "|---|---|---|---|---|",
    ]
    for r in sft["dev_calculate"]["rows"]:
        call = (
            r["tool_call"]["name"]
            if r.get("tool_call")
            else ("invalid" if r.get("invalid_call") else "—")
        )
        lines.append(
            f"| {r['id']} | {r['family']} | {'yes' if r['correct'] else 'no'} | "
            f"{r['reason']} | {call} |"
        )
    lines += ["", "### Sample answers (SFT, calculate mode)", ""]
    for r in sft["dev_calculate"]["rows"][:6]:
        final = (r.get("final") or "").replace("\n", " ⏎ ")[:300]
        lines.append(f"- **{r['id']}** → {final}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--budget", default="configs/budget.yaml")
    ap.add_argument("--max-updates", type=int, default=None)
    ap.add_argument(
        "--eval-only",
        action="store_true",
        help="re-evaluate a finished run's latest checkpoint and rewrite the report",
    )
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    return run(
        cfg,
        Path(args.config),
        pick_device(args.device),
        Path(args.budget),
        args.max_updates,
        args.eval_only,
    )


if __name__ == "__main__":
    sys.exit(main())
