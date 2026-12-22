# GRPO: t2_grpo_lr5e-6 (F9-01)

- Start: `runs/t2_sft/step_00000054.pt` (SFT; unchanged, also the KL reference). Trained: the first calculate-mode turn (tool request, or asking for a missing input).
- Prompts: 1734 train ({'calculation': 1368, 'missing_input': 366}), 92 held-out (SFT validation split); dropped: {'reference call is a tool error': 13}
- 200 updates × 8 prompts × 8 samples (temperature 1, ≤160 tokens); LR 5e-06 (warmup 10); KL coefficient 0.04; full-parameter AdamW
- Rewards: correct 1, wrong result 0.3, rejected call 0.1, no/malformed call 0; missing input asked 1, otherwise 0
- Zero-variance groups (no learning signal, skipped): 728/1600 (46%)

## Held-out prompts (greedy tool turn, SFT validation split)

Mean reward: SFT **0.916** → GRPO **0.898**.

| model | calculation prompts | correct | wrong_result | tool_error | invented_input | malformed_call | declined | no_call |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT | 73 | 64 | 3 | 0 | 4 | 2 | 0 | 0 |
| GRPO | 73 | 62 | 3 | 0 | 7 | 1 | 0 | 0 |

| model | missing-input prompts | asked_for_input | called_tool | other_text |
|---|---:|---:|---:|---:|
| SFT | 19 | 19 | 0 | 0 |
| GRPO | 19 | 19 | 0 | 0 |

`declined` on calculation prompts and `called_tool` on missing-input prompts are the two ways a policy could game the reward mix (always ask, or always call); both are shown so a rise is visible.

## Dev benchmark (`evaluation/cheme/dev.jsonl`, calculate mode, both turns)

Same harness as reports/t2_sft.md (greedy; the explanation turn is graded). Dev items share families with the SFT/GRPO calculation templates: in-distribution.

| model | correct | tool calls | ran without error | invalid calls |
|---|---:|---:|---:|---:|
| SFT | 13 / 52 | 48 | 22 | 2 |
| GRPO | 9 / 52 | 45 | 24 | 7 |

## Training curve

| updates | held-out mean reward |
|---:|---:|
| 0 | 0.916 |
| 25 | 0.878 |
| 50 | 0.879 |
| 75 | 0.872 |
| 100 | 0.862 |
| 125 | 0.877 |
| 150 | 0.882 |
| 175 | 0.899 |
| 200 | 0.898 |

Last 10 updates: sampled reward 0.839, KL 0.0156, grad norm 1.726, 59 tokens per completion.

## Sample held-out tool turns after GRPO

- **calculation-01397** (correct) → `<|tool_call|>{"name": "splitter_balance", "arguments": {"basis": "mass", "unit": "t/h", "feed": {"benzene": 782, "toluene": 109}, "fractions": [0.24]}}<|/tool_call|><|im_end|>`
- **calculation-00077** (invented_input) → `<|tool_call|>{"name": "splitter_balance", "arguments": {"basis": "molar", "unit": "mol/s", "feed": {"total": 1710, "fractions": {"A": 0.48, "B": 0.52}}, "fractions": [0.61]}}<|/tool_call|><|im_end|>`
- **calculation-01466** (wrong_result) → `<|tool_call|>{"name": "mixer_balance", "arguments": {"basis": "molar", "unit": "kmol/h", "inlets": [{"hexane": 446, "heptane": 371}, {"hexane": 268, "heptane": 469}]}}<|/tool_call|><|im_end|>`
- **missing_input-02104** (asked_for_input) → `The limiting reactant can only be identified when every reactant amount is known, and the amount of N2 in the feed was not given. Please provide the amount of N2 in the feed and I will calculate it. ⏎ FINAL: missing_data<|im_end|>`
- **calculation-00397** (malformed_call) → `<|tool_call|>{"name": "splitter_balance", "arguments": {"basis": "mass", "unit": "t/h", "feed": {"total": 1410, "fractions": {"hexane": 31, "heptane": 141}, "fractions": [0.21]}}<|/tool_call|><|im_end|>`
