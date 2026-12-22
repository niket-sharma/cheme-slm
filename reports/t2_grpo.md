# GRPO: t2_grpo (F9-01)

- Start: `runs/t2_sft/step_00000054.pt` (SFT; unchanged, also the KL reference). Trained: the first calculate-mode turn (tool request, or asking for a missing input).
- Prompts: 1734 train ({'calculation': 1368, 'missing_input': 366}), 92 held-out (SFT validation split); dropped: {'reference call is a tool error': 13}
- 200 updates × 8 prompts × 8 samples (temperature 1, ≤160 tokens); LR 1e-06 (warmup 10); KL coefficient 0.04; full-parameter AdamW
- Rewards: correct 1, wrong result 0.3, rejected call 0.1, no/malformed call 0; missing input asked 1, otherwise 0
- Zero-variance groups (no learning signal, skipped): 479/1600 (30%)

## Held-out prompts (greedy tool turn, SFT validation split)

Mean reward: SFT **0.916** → GRPO **0.908**.

| model | calculation prompts | correct | wrong_result | tool_error | invented_input | malformed_call | declined | no_call |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT | 73 | 64 | 3 | 0 | 4 | 2 | 0 | 0 |
| GRPO | 73 | 63 | 3 | 0 | 6 | 1 | 0 | 0 |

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
| GRPO | 12 / 52 | 48 | 24 | 2 |

## Training curve

| updates | held-out mean reward |
|---:|---:|
| 0 | 0.916 |
| 25 | 0.918 |
| 50 | 0.884 |
| 75 | 0.892 |
| 100 | 0.892 |
| 125 | 0.908 |
| 150 | 0.900 |
| 175 | 0.900 |
| 200 | 0.908 |

Last 10 updates: sampled reward 0.787, KL 0.0045, grad norm 1.442, 61 tokens per completion.

## Sample held-out tool turns after GRPO

- **calculation-01397** (correct) → `<|tool_call|>{"name": "splitter_balance", "arguments": {"basis": "mass", "unit": "t/h", "feed": {"benzene": 782, "toluene": 109}, "fractions": [0.24]}}<|/tool_call|><|im_end|>`
- **calculation-00077** (malformed_call) → `<|tool_call|>{"name": "splitter_balance", "arguments": {"basis": "molar", "unit": "mol/s", "feed": {"total": 1710, "fractions": {"A": 0.48, "B": 0.52}}, "fractions": [0.6.1]}}<|/tool_call|><|im_end|>`
- **calculation-00486** (invented_input) → `<|tool_call|>{"name": "mixer_balance", "arguments": {"basis": "mass", "unit": "kg/h", "inlets": [{"total": 665, "fractions": {"A": 0.75, "B": 0.25}}, {"total": 483, "fractions": {"A": 0.78, "B": 0.25}}]}}<|/tool_call|><|im_end|>`
- **calculation-01466** (wrong_result) → `<|tool_call|>{"name": "mixer_balance", "arguments": {"basis": "molar", "unit": "kmol/h", "inlets": [{"hexane": 446, "heptane": 371}, {"hexane": 268, "heptane": 469}]}}<|/tool_call|><|im_end|>`
- **missing_input-02104** (asked_for_input) → `I can't calculate this yet: the amount of N2 in the feed is missing. The limiting reactant can only be identified when every reactant amount is known. Once you give the amount of N2 in the feed, I can run the balance. ⏎ FINAL: missing_data<|im_end|>`
