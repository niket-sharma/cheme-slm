# GRPO with verifiable rewards (F9-01)

Reinforcement learning on top of the T2 SFT model, for the one turn where it fails most: the
first calculate-mode turn, where it must either request an allowlisted tool with the user's
numbers or ask for a missing input.

```bash
scripts/f9_01.sh     # GRPO (resumable) -> bundle -> fresh-process verify -> comparison report
uv run python -m cheme_slm.api.main --config configs/api_t2_grpo.yaml   # demo: http://127.0.0.1:8767
```

| Piece | Where |
|---|---|
| Trainer, reward, report | `src/cheme_slm/posttrain/grpo.py` |
| Settings | `configs/t2_grpo.yaml` (budget `t2_grpo` in `configs/budget.yaml`) |
| Tests | `tests/test_grpo.py` (hand-worked rewards, advantages, NaN guard, tiny end-to-end run) |
| Result | `reports/t2_grpo.md`, `runs/t2_grpo/` (metrics.jsonl, eval.jsonl, grpo_metrics.json) |
| Release / app / comparison | `configs/release_t2_grpo.yaml`, `configs/application_t2_grpo.yaml`, `configs/comparison_t2_grpo.yaml` |

## Reward (code only, no learned judge)

| Prompt | Outcome | Reward |
|---|---|---:|
| calculation | tool ran and its result equals the reference result | 1.0 |
| calculation | tool ran, different result | 0.3 |
| calculation | call rejected: a number the question does not give (the application's `invented_arguments`), or a tool error | 0.1 |
| calculation | malformed call, plain text, or declining | 0.0 |
| missing input | asks for the input (`FINAL: missing_data`, no invented numbers, no call) | 1.0 |
| missing input | anything else | 0.0 |

The reference result is the tool's output for the SFT conversation's call, re-run at load time:
rows whose reference is a tool error, fails the invented-input check, or no longer reproduces
are dropped and counted. A different call that gives the same result (inlets in another order)
counts as correct.

## Algorithm

Per update: 8 prompts from the SFT train split, 8 samples each at temperature 1.0 (≤160 tokens).
Advantage = (reward − group mean) / group std; groups with one reward value carry no signal and
are skipped (counted). One gradient step per batch, so the PPO ratio is 1 and the loss is
`−A · log p` plus `kl_coef` × the k3 KL estimate against the frozen SFT model, normalized over
all completion tokens. AdamW, LR 1e-6 with 10 warmup updates, grad clip 1.0. Full-parameter (no
LoRA): the 151M policy, its optimizer state and the reference fit in 8 GB.

## Reading the result

- Held-out = the SFT validation split's calculation and missing-input prompts (same templates as
  training, unseen rows). The SFT model already does well there, so this mostly checks nothing
  broke.
- The dev benchmark (52 items, both turns, graded) is the in-distribution transfer check; the
  frozen test split appears only in `reports/comparison.md`.
- Watch `declined` on calculation prompts and `called_tool` on missing-input prompts: a policy
  gaming the reward mix would raise one of them.
