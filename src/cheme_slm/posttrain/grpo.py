"""GRPO with verifiable rewards on the calculate-mode tool turn (F9-01).

``uv run python -m cheme_slm.posttrain.grpo --config configs/t2_grpo.yaml``

Starts from an SFT checkpoint (only read, never written) and trains the **first assistant turn
of calculate mode**: the turn where the model either requests one allowlisted tool or, when an
input is missing, asks for it. That turn is where the T2 SFT model fails most
(reports/comparison.md: 28/69 invalid tool calls, 20/69 tool errors); the explanation turn after
the tool result is left as SFT trained it and is still checked by the application.

* **Prompts:** the SFT train conversations of the configured categories (``calculation``,
  ``missing_input``), with the system and user messages exactly as SFT saw them. Each
  calculation carries its reference tool call and the tool's result. The SFT validation split
  is the held-out evaluation; the benchmark test split is never read.
* **Reward** (`reward`), computed by code, no learned judge: the call must parse, use only
  numbers the question gives (the application's `invented_arguments` check), run without a
  tool error, and its result must equal the reference result. A missing-input prompt is
  rewarded only for a reply that asks for the input (``FINAL: missing_data``, no invented
  numbers) and makes no call: the same test the application applies (`_no_call`).
* **GRPO:** ``group_size`` completions per prompt at ``temperature``; advantage = (reward -
  group mean) / group std. Groups where every completion has the same reward carry no signal
  and are skipped (counted in the metrics). One gradient step per batch, so the PPO ratio is
  exactly 1 and the clipped objective reduces to ``-A * log p``. A k3 KL estimate against the
  frozen SFT model (``kl_coef``) keeps the policy close to it. Token-level normalization over
  all completion tokens of the update.
* **Checks against reward hacking** (in the report): the outcome mix on held-out prompts
  (correct, wrong result, rejected, declined), declines on calculation prompts (an
  always-"missing" policy would show here), calls on missing-input prompts, and sample
  completions.

Full-parameter training with AdamW. The spec suggests LoRA to save memory; at 151M parameters
the policy, its optimizer state and the frozen reference fit in the 8 GB laptop GPU, so the
simpler full update is used. Checkpoints keep the pretraining checkpoint layout, so
`inference.bundle` exports them unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from cheme_slm.application.service import invented_arguments, numbers, unsupported_numbers
from cheme_slm.application.tools import run_tool
from cheme_slm.config import GrpoConfig, GrpoRewards, load_grpo_config
from cheme_slm.contracts import EOS_TOKEN, tokenizer_hash
from cheme_slm.contracts import CheckpointKeys as K
from cheme_slm.inference.generate import GenerationConfig, generate
from cheme_slm.model import Decoder
from cheme_slm.posttrain.formatting import IM_END, parse_assistant, render
from cheme_slm.train import checkpoint as ckpt

LOADER_VERSION = 1
_FINAL = re.compile(r"^\s*FINAL:\s*(.+?)\s*$", re.M)
_MISSING = re.compile(r"FINAL:\s*missing_data")


# --- prompts and rewards -------------------------------------------------------------------------


@dataclass(frozen=True)
class Prompt:
    id: str
    kind: str  # calculation | missing_input
    family: str
    messages: tuple[dict[str, Any], ...]  # system + user, as in the SFT conversation
    gold_call: dict[str, Any] | None
    gold_result: dict[str, Any] | None

    @property
    def question(self) -> str:
        return self.messages[1]["content"]


def load_prompts(
    path: Path, categories: Sequence[str], rtol: float
) -> tuple[list[Prompt], Counter[str]]:
    """Prompts from SFT conversations, and counts of rows dropped (with the reason).

    A calculation is kept only if its reference call passes the application's own checks and
    re-running it reproduces the stored result, so the best reward is reachable.
    """
    out: list[Prompt] = []
    dropped: Counter[str] = Counter()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["category"] not in categories:
            continue
        msgs = r["messages"]
        head = ({**msgs[0]}, {**msgs[1]})
        if r["category"] == "missing_input":
            if not _MISSING.search(msgs[-1].get("content", "")):
                dropped["missing_input without FINAL: missing_data"] += 1
                continue
            out.append(Prompt(r["id"], "missing_input", r.get("family", ""), head, None, None))
            continue
        call = msgs[2].get("tool_call")
        if call is None or msgs[3]["role"] != "tool":
            dropped["calculation without a tool call"] += 1
            continue
        gold = json.loads(msgs[3]["content"])
        if "error" in gold:  # SFT teaches the reply to a tool error; no call can reach `correct`
            dropped["reference call is a tool error"] += 1
            continue
        if invented_arguments(call, msgs[1]["content"], rtol):
            dropped["reference call fails the invented-input check"] += 1
            continue
        if not results_match(run_tool(call), gold, 1e-9):
            dropped["reference result not reproduced by the tool"] += 1
            continue
        out.append(Prompt(r["id"], "calculation", r.get("family", ""), head, call, gold))
    return out, dropped


def results_match(a: Any, b: Any, rtol: float) -> bool:
    """Same structure and strings; numbers within ``rtol`` (relative) or 1e-9 (absolute)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return abs(a - b) <= rtol * max(abs(a), abs(b)) + 1e-9
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a) == set(b) and all(results_match(a[k], b[k], rtol) for k in a)
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(
            results_match(x, y, rtol) for x, y in zip(a, b, strict=True)
        )
    return a == b


def asks_for_input(text: str, question: str, rtol: float) -> bool:
    """The application's missing-input test (`ApplicationService._no_call`)."""
    if not _MISSING.search(text):
        return False
    finals = _FINAL.findall(text)
    if finals and numbers(finals[-1]):
        return False
    return not unsupported_numbers(text, [question], rtol)


def reward(
    p: Prompt, text: str, rewards: GrpoRewards, number_rtol: float, result_rtol: float
) -> tuple[float, str]:
    """(reward, outcome) for one generated tool turn (text after the assistant header)."""
    turn = parse_assistant(text)
    if p.kind == "missing_input":
        if "content" in turn and asks_for_input(turn["content"], p.question, number_rtol):
            return rewards.missing_ok, "asked_for_input"
        if "content" in turn:
            return rewards.missing_wrong, "other_text"
        return rewards.missing_wrong, "called_tool"
    if "tool_call_error" in turn:
        return rewards.no_call, "malformed_call"
    if "content" in turn:
        declined = bool(_MISSING.search(turn["content"]))
        return rewards.no_call, "declined" if declined else "no_call"
    call = turn["tool_call"]
    if invented_arguments(call, p.question, number_rtol):
        return rewards.rejected_call, "invented_input"
    res = run_tool(call)
    if "error" in res:
        return rewards.rejected_call, "tool_error"
    if results_match(res, p.gold_result, result_rtol):
        return rewards.correct, "correct"
    return rewards.wrong_result, "wrong_result"


def group_advantages(r: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """r [P, G] -> (advantages [P, G], active [P]); a group with one reward value is inactive."""
    std = r.std(dim=1, unbiased=False)
    active = std > eps
    adv = (r - r.mean(dim=1, keepdim=True)) / (std[:, None] + eps)
    return torch.where(active[:, None], adv, torch.zeros_like(adv)), active


# --- sampling and log-probabilities ---------------------------------------------------------------


def completion_mask(new: torch.Tensor, stop_ids: Sequence[int]) -> torch.Tensor:
    """new [N, T] -> bool mask of the tokens up to and including the first stop token."""
    is_stop = torch.zeros_like(new, dtype=torch.bool)
    for s in stop_ids:
        is_stop |= new == s
    before = torch.cumsum(is_stop.int(), dim=1) - is_stop.int()  # stops strictly before
    return before == 0


def sequence_logprobs(
    model: Decoder, prompt: Sequence[int], new: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """Per-token log p of ``new`` [N, T] after ``prompt`` -> [N, T] (float32)."""
    n, t = new.shape
    lp = len(prompt)
    head = torch.tensor(prompt, dtype=torch.int64, device=device).expand(n, lp)
    seq = torch.cat([head, new.to(device)], dim=1)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        h, _ = model.hidden_states(seq[:, :-1])
    hc = h[:, lp - 1 :].float()
    logits = hc @ model.output_weight.float().t()
    return torch.log_softmax(logits, dim=-1).gather(-1, new.to(device)[..., None]).squeeze(-1)


@dataclass
class Group:
    prompt: Prompt
    ids: list[int]
    new: torch.Tensor  # [G, T]
    mask: torch.Tensor  # [G, T]
    texts: list[str]
    rewards: list[float]
    outcomes: list[str]


def sample_group(
    model: Decoder,
    tok,
    p: Prompt,
    cfg: GrpoConfig,
    device: torch.device,
    generator: torch.Generator | None,
) -> Group:
    ids = render(tok, list(p.messages), add_generation_prompt=True).ids
    stops = [tok.special_id(IM_END), tok.special_id(EOS_TOKEN)]
    x = torch.tensor([ids] * cfg.group_size, dtype=torch.int64, device=device)
    gen = GenerationConfig(
        cfg.max_new_tokens, eos_id=stops[0], temperature=cfg.temperature, top_p=cfg.top_p
    )
    new = generate(model, x, gen, generator=generator)
    mask = completion_mask(new, stops)
    texts = [tok.decode(row[m].tolist()) for row, m in zip(new, mask, strict=True)]
    scored = [reward(p, t, cfg.rewards, cfg.number_rtol, cfg.result_rtol) for t in texts]
    return Group(p, ids, new, mask, texts, [s[0] for s in scored], [s[1] for s in scored])


@torch.no_grad()
def evaluate(
    model: Decoder, tok, prompts: Sequence[Prompt], cfg: GrpoConfig, device: torch.device
) -> dict[str, Any]:
    """Greedy tool turn on held-out prompts: mean reward and outcome counts per kind."""
    stops = [tok.special_id(IM_END), tok.special_id(EOS_TOKEN)]
    gen = GenerationConfig(cfg.max_new_tokens, eos_id=stops[0])
    out: dict[str, Any] = {"n": len(prompts), "reward_sum": 0.0, "by_kind": {}, "rows": []}
    for p in prompts:
        ids = render(tok, list(p.messages), add_generation_prompt=True).ids
        new = generate(model, torch.tensor([ids], device=device), gen)
        m = completion_mask(new, stops)[0]
        text = tok.decode(new[0][m].tolist())
        r, o = reward(p, text, cfg.rewards, cfg.number_rtol, cfg.result_rtol)
        out["reward_sum"] += r
        k = out["by_kind"].setdefault(p.kind, {"n": 0, "outcomes": Counter()})
        k["n"] += 1
        k["outcomes"][o] += 1
        out["rows"].append({"id": p.id, "kind": p.kind, "family": p.family, "outcome": o,
                            "reward": r, "text": text})  # fmt: skip
    out["mean_reward"] = out["reward_sum"] / max(len(prompts), 1)
    for k in out["by_kind"].values():
        k["outcomes"] = dict(k["outcomes"])
    return out


# --- training ------------------------------------------------------------------------------------


def lr_at(cfg: GrpoConfig, update: int) -> float:
    """Linear warmup over ``warmup_updates`` (update counts from 0), then constant."""
    if cfg.warmup_updates == 0:
        return cfg.lr
    return cfg.lr * min(1.0, (update + 1) / cfg.warmup_updates)


def grpo_step(
    model: Decoder,
    ref: Decoder,
    opt: torch.optim.Optimizer,
    groups: Sequence[Group],
    cfg: GrpoConfig,
    lr: float,
    device: torch.device,
) -> dict[str, Any]:
    """One optimizer update from sampled groups. Returns the update's statistics."""
    r = torch.tensor([g.rewards for g in groups], dtype=torch.float32)
    adv, active = group_advantages(r)
    stats: dict[str, Any] = {
        "reward_mean": float(r.mean()),
        "groups": len(groups),
        "zero_variance_groups": int((~active).sum()),
        "completion_tokens": int(sum(int(g.mask.sum()) for g in groups)),
        "outcomes": dict(Counter(o for g in groups for o in g.outcomes)),
    }
    act = [i for i in range(len(groups)) if bool(active[i])]
    total = sum(int(groups[i].mask.sum()) for i in act)
    if not act or total == 0:
        stats.update(trained_tokens=0, loss=0.0, kl=0.0, grad_norm=0.0, skipped=True)
        return stats
    model.train()
    opt.zero_grad(set_to_none=True)
    loss_sum = kl_sum = 0.0
    for i in act:
        g = groups[i]
        keep = g.mask.to(device)
        mask = keep.float()
        a = adv[i].to(device)[:, None]
        logp = sequence_logprobs(model, g.ids, g.new, device)
        with torch.no_grad():
            ref_lp = sequence_logprobs(ref, g.ids, g.new, device)
        # Masked before exp: padding after the stop token can have very low log p, and an
        # overflowing exp would turn masked positions into NaN gradients.
        d = torch.where(keep, ref_lp - logp, torch.zeros_like(logp))
        kl = torch.exp(d) - d - 1.0
        tok_loss = -a * torch.where(keep, logp, torch.zeros_like(logp)) + cfg.kl_coef * kl
        loss = (tok_loss * mask).sum() / total
        loss.backward()
        loss_sum += float(loss.detach())
        kl_sum += float((kl.detach() * mask).sum())
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    for pg in opt.param_groups:
        pg["lr"] = lr
    opt.step()
    opt.zero_grad(set_to_none=True)
    stats.update(trained_tokens=total, loss=loss_sum, kl=kl_sum / total,
                 grad_norm=float(gn), skipped=False)  # fmt: skip
    return stats


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _budget(cfg: GrpoConfig, path: Path) -> float:
    """Recorded minutes for this run; refuses a config whose generated-token cap exceeds it."""
    runs = (yaml.safe_load(path.read_text()) or {}).get("runs") or {}
    if cfg.budget not in runs:
        raise SystemExit(
            f"grpo.budget={cfg.budget!r} has no entry under runs: in {path}; record the limit "
            "before training (AGENTS.md §6)"
        )
    b = runs[cfg.budget]
    cap = cfg.updates * cfg.prompts_per_update * cfg.group_size * cfg.max_new_tokens
    if cap > int(b["max_tokens"]):
        raise SystemExit(
            f"up to {cap:,} sampled tokens exceeds budget max_tokens {b['max_tokens']}"
        )
    return float(b["max_minutes"])


def _git_commit() -> str | None:
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()  # fmt: skip
    except Exception:  # noqa: BLE001
        return None


def _prune(run_dir: Path, keep: Path) -> None:
    for p in run_dir.glob("step_*.pt"):
        if p != keep:
            p.unlink()


def run(
    cfg: GrpoConfig,
    config_path: Path,
    device: torch.device,
    budget_path: Path,
    max_updates: int | None = None,
    dev: bool = True,
) -> int:
    from cheme_slm.posttrain.sft import dev_benchmark
    from cheme_slm.tokenization.adapter import ChemeTokenizer

    max_minutes = _budget(cfg, budget_path)
    run_dir = Path(cfg.run_dir)
    tok = ChemeTokenizer.load(cfg.tokenizer_dir)
    base_path = Path(cfg.base_checkpoint)
    base = ckpt.load(base_path, map_location="cpu")
    if base[K.PROVENANCE].get("tokenizer_sha256") != tokenizer_hash(cfg.tokenizer_dir):
        raise SystemExit("base checkpoint was trained with a different tokenizer")
    mcfg = base[K.CONFIG].model
    train, drop_tr = load_prompts(Path(cfg.data_dir) / "train.jsonl", cfg.categories,
                                  cfg.number_rtol)  # fmt: skip
    val, drop_va = load_prompts(Path(cfg.data_dir) / "val.jsonl", cfg.categories,
                                cfg.number_rtol)  # fmt: skip
    if len(train) < cfg.prompts_per_update:
        raise SystemExit(f"only {len(train)} usable prompts")

    torch.manual_seed(cfg.seed)
    model = Decoder(mcfg)
    model.load_state_dict(base[K.MODEL])
    ref = Decoder(mcfg)
    ref.load_state_dict(base[K.MODEL])
    model.to(device)
    ref.to(device).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=tuple(cfg.betas),
                            weight_decay=cfg.weight_decay)  # fmt: skip
    prov = {
        **base[K.PROVENANCE],
        "stage": "grpo",
        "grpo_config_path": str(config_path),
        "grpo_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "base_checkpoint": str(base_path),
        "base_checkpoint_sha256": _sha(base_path),
        "sft_train_sha256": _sha(Path(cfg.data_dir) / "train.jsonl"),
        "git_commit": _git_commit(),
        "torch": torch.__version__,
    }
    base_config = base[K.CONFIG]
    del base

    update, sampled = 0, 0
    latest = ckpt.latest_path(run_dir)
    if latest is not None:
        st = ckpt.load(latest, map_location=str(device))
        model.load_state_dict(st[K.MODEL])
        opt.load_state_dict(st[K.OPTIMIZER])
        update, sampled = int(st[K.UPDATES]), int(st[K.CONSUMED_VALID_TOKENS])
        print(f"resumed from {latest} at update {update}", flush=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    def save() -> Path:
        path = ckpt.save(run_dir, {
            K.MODEL: model.state_dict(), K.OPTIMIZER: opt.state_dict(),
            K.CONSUMED_VALID_TOKENS: sampled, K.UPDATES: update,
            K.LOADER_STATE: {"version": LOADER_VERSION}, K.RNG: ckpt.rng_state(),
            K.CONFIG: base_config, K.PROVENANCE: prov,
        })  # fmt: skip
        _prune(run_dir, path)
        return path

    def log_eval(tag: str) -> dict[str, Any]:
        t0 = time.time()
        res = evaluate(model, tok, val, cfg, device)
        rec = {"updates": update, "tag": tag, "mean_reward": res["mean_reward"],
               "by_kind": res["by_kind"], "seconds": round(time.time() - t0, 1)}  # fmt: skip
        with open(run_dir / "eval.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"eval @ {update}: mean reward {res['mean_reward']:.3f} {res['by_kind']}", flush=True)
        return res

    base_eval_path = run_dir / "base_eval.json"
    if not base_eval_path.exists():
        res = log_eval("sft")
        base_dev = (
            dev_benchmark(
                model, tok, Path(cfg.dev_benchmark), "calculate", cfg.explain_max_new_tokens, device
            )  # fmt: skip
            if dev
            else None
        )
        base_eval_path.write_text(json.dumps({"val": res, "dev": base_dev}, default=str))

    limit = cfg.updates if max_updates is None else min(cfg.updates, max_updates)
    t_start = time.time()
    reason = "updates"
    while update < limit:
        if (time.time() - t_start) / 60 >= max_minutes:
            reason = "max_minutes"
            break
        t0 = time.time()
        pick = random.Random(cfg.seed * 1_000_003 + update).sample(train, cfg.prompts_per_update)
        gen = torch.Generator(device=device).manual_seed(cfg.seed + update)
        groups = [sample_group(model, tok, p, cfg, device, gen) for p in pick]
        t_gen = time.time() - t0
        stats = grpo_step(model, ref, opt, groups, cfg, lr_at(cfg, update), device)
        update += 1
        sampled += stats["completion_tokens"]
        stats.update(updates=update, lr=lr_at(cfg, update - 1), seconds=round(time.time() - t0, 2),
                     gen_seconds=round(t_gen, 2), time=time.time())  # fmt: skip
        with open(run_dir / "metrics.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(stats) + "\n")
        print(f"upd {update:4d} | reward {stats['reward_mean']:.3f} | zero-var "
              f"{stats['zero_variance_groups']}/{stats['groups']} | kl {stats['kl']:.4f} | "
              f"{stats['seconds']:.1f}s | {stats['outcomes']}", flush=True)  # fmt: skip
        if update % cfg.checkpoint_interval_updates == 0 or update == limit:
            save()
        if update % cfg.eval_interval_updates == 0 and update < cfg.updates:
            log_eval("during")
    if reason == "max_minutes" or update < cfg.updates:
        save()
        print(f"stopped ({reason}) at update {update} of {cfg.updates}; re-run to resume")
        return 0

    final = log_eval("final")
    after_dev = (
        dev_benchmark(
            model, tok, Path(cfg.dev_benchmark), "calculate", cfg.explain_max_new_tokens, device
        )  # fmt: skip
        if dev
        else None
    )
    before = json.loads(base_eval_path.read_text())
    summary = {
        "prompts": {
            "train": len(train),
            "val": len(val),
            "train_by_kind": dict(Counter(p.kind for p in train)),
            "dropped": dict(drop_tr + drop_va),
        },  # fmt: skip
        "before": before,
        "after": {"val": final, "dev": after_dev},
        "metrics": [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines()],
        "evals": [json.loads(x) for x in (run_dir / "eval.jsonl").read_text().splitlines()],
        "checkpoint": str(ckpt.latest_path(run_dir)),
    }
    (run_dir / "grpo_metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    report = Path(cfg.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_report(cfg, summary))
    print(f"report: {report}")
    return 0


# --- report --------------------------------------------------------------------------------------

_CALC_OUTCOMES = ("correct", "wrong_result", "tool_error", "invented_input", "malformed_call",
                  "declined", "no_call")  # fmt: skip
_MISS_OUTCOMES = ("asked_for_input", "called_tool", "other_text")


def _kind_row(label: str, ev: dict[str, Any], kind: str, cols: Sequence[str]) -> str:
    k = ev["by_kind"].get(kind, {"n": 0, "outcomes": {}})
    return (
        f"| {label} | {k['n']} | " + " | ".join(str(k["outcomes"].get(c, 0)) for c in cols) + " |"
    )


def render_report(cfg: GrpoConfig, s: dict[str, Any]) -> str:
    b, a = s["before"], s["after"]
    ms = s["metrics"]
    tail = ms[-min(10, len(ms)) :]
    zero = sum(m["zero_variance_groups"] for m in ms)
    groups = sum(m["groups"] for m in ms)
    lines = [
        f"# GRPO: {cfg.name} (F9-01)",
        "",
        f"- Start: `{cfg.base_checkpoint}` (SFT; unchanged, also the KL reference). Trained: the "
        "first calculate-mode turn (tool request, or asking for a missing input).",
        f"- Prompts: {s['prompts']['train']} train ({s['prompts']['train_by_kind']}), "
        f"{s['prompts']['val']} held-out (SFT validation split); dropped: "
        f"{s['prompts']['dropped'] or 'none'}",
        f"- {len(ms)} updates × {cfg.prompts_per_update} prompts × {cfg.group_size} samples "
        f"(temperature {cfg.temperature:g}, ≤{cfg.max_new_tokens} tokens); LR {cfg.lr:g} "
        f"(warmup {cfg.warmup_updates}); KL coefficient {cfg.kl_coef:g}; full-parameter AdamW",
        f"- Rewards: correct {cfg.rewards.correct:g}, wrong result {cfg.rewards.wrong_result:g}, "
        f"rejected call {cfg.rewards.rejected_call:g}, no/malformed call {cfg.rewards.no_call:g}; "
        f"missing input asked {cfg.rewards.missing_ok:g}, otherwise "
        f"{cfg.rewards.missing_wrong:g}",
        f"- Zero-variance groups (no learning signal, skipped): {zero}/{groups} "
        f"({100 * zero / max(groups, 1):.0f}%)",
        "",
        "## Held-out prompts (greedy tool turn, SFT validation split)",
        "",
        f"Mean reward: SFT **{b['val']['mean_reward']:.3f}** → GRPO "
        f"**{a['val']['mean_reward']:.3f}**.",
        "",
        "| model | calculation prompts | " + " | ".join(_CALC_OUTCOMES) + " |",
        "|---|---:|" + "---:|" * len(_CALC_OUTCOMES),
        _kind_row("SFT", b["val"], "calculation", _CALC_OUTCOMES),
        _kind_row("GRPO", a["val"], "calculation", _CALC_OUTCOMES),
        "",
        "| model | missing-input prompts | " + " | ".join(_MISS_OUTCOMES) + " |",
        "|---|---:|" + "---:|" * len(_MISS_OUTCOMES),
        _kind_row("SFT", b["val"], "missing_input", _MISS_OUTCOMES),
        _kind_row("GRPO", a["val"], "missing_input", _MISS_OUTCOMES),
        "",
        "`declined` on calculation prompts and `called_tool` on missing-input prompts are the "
        "two ways a policy could game the reward mix (always ask, or always call); both are "
        "shown so a rise is visible.",
        "",
    ]
    if b.get("dev") and a.get("dev"):
        bd, ad = b["dev"], a["dev"]
        lines += [
            f"## Dev benchmark (`{cfg.dev_benchmark}`, calculate mode, both turns)",
            "",
            "Same harness as reports/t2_sft.md (greedy; the explanation turn is graded). Dev "
            "items share families with the SFT/GRPO calculation templates: in-distribution.",
            "",
            "| model | correct | tool calls | ran without error | invalid calls |",
            "|---|---:|---:|---:|---:|",
            f"| SFT | {bd['correct']} / {bd['n']} | {bd['tool_calls']} | {bd['tool_calls_ok']} | "
            f"{bd['invalid_calls']} |",
            f"| GRPO | {ad['correct']} / {ad['n']} | {ad['tool_calls']} | {ad['tool_calls_ok']} | "
            f"{ad['invalid_calls']} |",
            "",
        ]
    lines += ["## Training curve", "", "| updates | held-out mean reward |", "|---:|---:|"]
    lines += [f"| {e['updates']} | {e['mean_reward']:.3f} |" for e in s["evals"]]
    mean = lambda k: sum(m[k] for m in tail) / len(tail)  # noqa: E731
    lines += [
        "",
        f"Last {len(tail)} updates: sampled reward {mean('reward_mean'):.3f}, KL "
        f"{mean('kl'):.4f}, grad norm {mean('grad_norm'):.3f}, "
        f"{mean('completion_tokens') / (cfg.prompts_per_update * cfg.group_size):.0f} tokens "
        f"per completion.",
        "",
        "## Sample held-out tool turns after GRPO",
        "",
    ]
    seen: set[str] = set()
    for r in a["val"]["rows"]:
        if r["outcome"] in seen:
            continue
        seen.add(r["outcome"])
        text = r["text"].replace("\n", " ⏎ ")[:260]
        lines.append(f"- **{r['id']}** ({r['outcome']}) → `{text}`")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--budget", default="configs/budget.yaml")
    ap.add_argument("--max-updates", type=int, default=None, help="stop early (resumable)")
    ap.add_argument("--no-dev", action="store_true", help="skip the dev benchmark (tests)")
    a = ap.parse_args(argv)
    cfg = load_grpo_config(a.config)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                       if a.device == "auto" else a.device)  # fmt: skip
    return run(cfg, Path(a.config), dev, Path(a.budget), a.max_updates, not a.no_dev)


if __name__ == "__main__":
    sys.exit(main())
