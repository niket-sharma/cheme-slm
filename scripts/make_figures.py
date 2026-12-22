"""Evaluation figures for the reports and the model card (static PNGs, light mode).

    uv run --with matplotlib python scripts/make_figures.py

Reads only recorded results (runs/*/eval.jsonl, runs/*/metrics.jsonl, reports/comparison.json,
runs/t2_sft/sft_metrics.json) and writes reports/figures/*.png. Nothing is simulated.
Palette: the dataviz skill's validated categorical slots (blue, orange, aqua), in fixed order.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TOOL_FAMILIES = {  # dev families with an allowlisted tool (src/cheme_slm/application/tools.py)
    "pressure_gauge_absolute", "temperature_vs_difference", "molar_mass_basis", "mixer_balance",
    "splitter_balance", "limiting_reactant", "reactor_conversion_balance",
}  # fmt: skip


def _style(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _save(fig, name: str, rect=(0, 0, 1, 1)) -> None:
    fig.tight_layout(rect=rect)
    fig.savefig(OUT / name, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"wrote reports/figures/{name}")


def pretraining_curves() -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for run, label, color in (("t1", "T1 · 50.6M", BLUE), ("t2", "T2 · 151M", ORANGE)):
        ev = _jsonl(ROOT / "runs" / run / "eval.jsonl")
        x = [e["consumed_valid_tokens"] / 1e9 for e in ev]
        y = [e["weighted_ce"] for e in ev]
        ax.plot(x, y, color=color, linewidth=2)
        ax.plot(x[-1], y[-1], "o", color=color, markersize=7, markeredgecolor="white")
        ax.annotate(f"{label}  {y[-1]:.3f}", (x[-1], y[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)  # fmt: skip
    _style(ax, "Held-out loss during pretraining (lower is better)",
           "tokens seen (billions)", "weighted cross-entropy (nats/token)")  # fmt: skip
    ax.set_xlim(0, 4.3)
    ax.text(0.02, 0.04, "Unigram baseline ≈ 7.2 (off the scale)", transform=ax.transAxes,
            color=INK2, fontsize=8)  # fmt: skip
    _save(fig, "pretraining_loss.png")


def bucket_bars() -> None:
    t1 = _jsonl(ROOT / "runs" / "t1" / "eval.jsonl")[-1]["buckets"]
    t2 = _jsonl(ROOT / "runs" / "t2" / "eval.jsonl")[-1]["buckets"]
    names = sorted(t1, key=lambda b: t1[b]["ce"])
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    w = 0.38
    for i, (d, label, color) in enumerate(((t1, "T1 · 50.6M", BLUE), (t2, "T2 · 151M", ORANGE))):
        xs = [j + (i - 0.5) * (w + 0.02) for j in range(len(names))]
        ys = [d[b]["ce"] for b in names]
        ax.bar(xs, ys, width=w, color=color, label=label)
        for x, y in zip(xs, ys, strict=True):
            ax.text(x, y + 0.04, f"{y:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(names)), [n.replace("_", " ") for n in names])
    _style(ax, "Final held-out loss by data bucket", "", "cross-entropy (nats/token)")
    ax.legend(frameon=False, loc="upper left")
    _save(fig, "pretraining_buckets.png")


def comparison() -> None:
    d = json.loads((ROOT / "reports" / "comparison.json").read_text())["systems"]
    rows = [  # (system id, label, group colour)
        ("tools_only", "Tools alone (oracle inputs)", INK2),
        ("qwen3-0.6b", "Qwen3-0.6B (reference)", INK2),
        ("app_calculate", "T1 app · calculate", BLUE),
        ("t2_app_calculate", "T2 app · calculate", ORANGE),
        ("base", "T1 base model", BLUE),
        ("t2_base", "T2 base model", ORANGE),
        ("sft", "T1 fine-tuned model", BLUE),
        ("t2_sft", "T2 fine-tuned model", ORANGE),
        ("smollm-135m", "SmolLM-135M (reference)", INK2),
        ("smollm-135m-instruct", "SmolLM-135M-Instruct (reference)", INK2),
        ("app_direct", "T1 app · direct", BLUE),
        ("t2_app_direct", "T2 app · direct", ORANGE),
    ]
    rows = [r for r in rows if r[0] in d][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for i, (sid, _label, color) in enumerate(rows):
        s = d[sid]
        lo, hi = (100 * v for v in s["ci"])
        ax.plot([lo, hi], [i, i], color=color, linewidth=2, alpha=0.45, solid_capstyle="round")
        ax.plot(100 * s["accuracy"], i, "o", color=color, markersize=8, markeredgecolor="white")
        ax.text(hi + 1, i, f"{s['correct']}/{s['n']}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    _style(ax, "Frozen test set: correct answers with 95% intervals", "accuracy (%)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlim(0, 50)
    ax.legend(handles=[Patch(color=BLUE, label="T1 (50.6M, ours)"),
                       Patch(color=ORANGE, label="T2 (151M, ours)"),
                       Patch(color=INK2, label="reference / tools")],
              frameon=False, loc="lower right")  # fmt: skip
    fig.text(0.01, 0.01, "69 items, 12 families; intervals: family-cluster bootstrap. "
             "Provisional: items not yet human-reviewed.", fontsize=8, color=INK2)  # fmt: skip
    _save(fig, "comparison_test.png", rect=(0, 0.04, 1, 1))


def dev_families() -> None:
    rows = json.loads((ROOT / "runs" / "t2_sft" / "sft_metrics.json").read_text())
    rows = rows["sft"]["dev_calculate"]["rows"]
    fam: dict[str, list[int]] = {}
    for r in rows:
        c = fam.setdefault(r["family"], [0, 0])
        c[0] += bool(r["correct"])
        c[1] += 1
    order = sorted(fam, key=lambda f: (f not in TOOL_FAMILIES, -fam[f][0] / fam[f][1], f))[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.4))
    for i, f in enumerate(order):
        c, n = fam[f]
        color = BLUE if f in TOOL_FAMILIES else ORANGE
        ax.barh(i, n, color="#f0f0f0", height=0.62)
        ax.barh(i, c, color=color, height=0.62)
        ax.text(n + 0.08, i, f"{c}/{n}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(order)), [f.replace("_", " ") for f in order])
    _style(ax, "T2 fine-tuned, calculate mode: dev questions correct by family", "questions")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    tool = [fam[f] for f in fam if f in TOOL_FAMILIES]
    none = [fam[f] for f in fam if f not in TOOL_FAMILIES]
    handles = [
        Patch(color=BLUE, label=f"has a tool: {sum(c for c, _ in tool)}/{sum(n for _, n in tool)}"),
        Patch(color=ORANGE, label=f"no tool: {sum(c for c, _ in none)}/{sum(n for _, n in none)}"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.1),
              ncol=2)  # fmt: skip
    _save(fig, "dev_by_family.png")


def grpo() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for run, label, color in (("t2_grpo", "LR 1e-6", BLUE), ("t2_grpo_lr5e-6", "LR 5e-6", ORANGE)):
        ev = _jsonl(ROOT / "runs" / run / "eval.jsonl")
        a.plot([e["updates"] for e in ev], [e["mean_reward"] for e in ev], color=color,
               linewidth=2, marker="o", markersize=4, label=label)  # fmt: skip
        m = _jsonl(ROOT / "runs" / run / "metrics.jsonl")
        k = 20
        sm = [sum(x["reward_mean"] for x in m[i - k : i]) / k for i in range(k, len(m) + 1)]
        b.plot(range(k, len(m) + 1), sm, color=color, linewidth=2, label=label)
    a.axhline(0.916, color=INK2, linewidth=1, linestyle=(0, (3, 3)))
    a.text(2, 0.918, "SFT start 0.916", color=INK2, fontsize=8, va="bottom")
    _style(a, "Held-out reward, greedy (what the app uses)", "updates", "mean reward")
    _style(b, "Training reward, sampled (20-update mean)", "updates", "mean reward")
    a.legend(frameon=False, loc="lower right")
    _save(fig, "grpo_rewards.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pretraining_curves()
    bucket_bars()
    comparison()
    dev_families()
    grpo()


if __name__ == "__main__":
    main()
