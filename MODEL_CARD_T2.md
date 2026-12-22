---
language:
  - en
license: apache-2.0
pipeline_tag: text-generation
tags:
  - chemical-engineering
  - from-scratch
  - small-language-model
  - tool-use
---

# ChemE-SLM-151M-SFT

**Status: research artifact.** The weights are released under Apache-2.0 (see *License and
attribution*). **The evaluation results are provisional:** the benchmark questions are
agent-drafted and have not yet had a human review.

A 151M-parameter language model for chemical engineering, **pretrained from random weights**
on 3.5B tokens and fine-tuned to answer in a chat format and to request verified calculation
tools. It's a learning project: every layer (tokenizer, model, trainer, data pipeline, fine-tuning,
tools, evaluation) was written for it. It runs with the `cheme-slm` code, not with
`transformers`.

## Model

| | |
|---|---|
| Architecture | Decoder-only transformer: 20 layers, width 768, 12 query / 4 KV heads (GQA), head dim 64, SwiGLU FFN 2048, RoPE, QK-norm, RMSNorm, tied embeddings |
| Parameters | 151,028,992 |
| Context | 2,048 tokens |
| Tokenizer | Byte-level BPE, 32,768 tokens, digits split singly, frozen (SHA-256 `877fa75f…`) |
| Pretraining | 3.5B tokens from scratch (13,352 updates of 262,144 tokens), peak LR 3.125e-4, on a Colab Pro A100 in ~12 h (~82k tokens/s) |
| Fine-tuning | Full SFT, 54 updates on 3,900 verified conversations (`cheme-chat-v1`), loss on assistant tokens only; same recipe as the 50M model |
| Weights | `model.safetensors` (float32); SFT checkpoint SHA-256 `255f6316…` |
| Decoding | Greedy; no-repeat 20-gram (`generation_config.json`) |

![Held-out loss during pretraining](figures/pretraining_loss.png)

**Held-out pretraining loss** is 2.745 nats/token (unigram baseline 7.234), lower than the 50M
model (3.087) on every data bucket. The `scale` gate passed: finite loss, all tokens consumed,
identical logits after reload, provenance recorded.

![Final held-out loss by bucket](figures/pretraining_buckets.png)

## Intended use

A demonstration of a small domain model inside an application that keeps the model away from
the arithmetic. The user picks one of three modes:

- **calculate:** the model writes a request for one allowlisted, verified tool (`chemverify`:
  pressure conversions, temperature conversions, molar mass, mole/mass fractions, mixer,
  splitter, reactor conversion, limiting reactant). The tool computes; the model explains, and
  a failed explanation is replaced by a fixed template. Generated code is never executed.
- **direct:** the model answers on its own.
- **grounded:** the model answers from retrieved Wikipedia passages and must cite them.

**Not for engineering decisions.** Free-text answers are often fluent but wrong.

## Training data

Open, license-recorded sources: FineWeb-Edu (ODC-By), peS2o (ODC-By), chemistry-filtered
Wikipedia (CC-BY-SA 3.0), BIGPATENT CPC section C (CC-BY-4.0), OpenWebMath (ODC-By), and
permissively licensed ChemE Python libraries (BSD-3-Clause / MIT). Benchmark questions and
answers were removed by normalized exact match. **No proprietary or employer data.** SFT data
is template-generated with every number checked by `chemverify`, plus 22 agent-drafted seed
conversations awaiting human review.

## Evaluation

**Frozen test set:** 69 items in 12 problem families (57 numeric, 12 where the right answer is
`missing_data`, `infeasible` or `inconsistent`). Greedy decoding, the same items and grader for
every row, 95% family-cluster bootstrap intervals. **Provisional:** the items are agent-drafted
and not yet human-reviewed.

![Frozen test set results](figures/comparison_test.png)

| System | Correct (of 69) |
|---|---:|
| This model, application in calculate mode | 6 |
| ChemE-SLM-50M, application in calculate mode | 8 |
| This model alone (no tools) | 1 |
| This model's pretrained base (plain prompt) | 3 |
| Qwen3-0.6B (reference, non-thinking) | 9 |
| Tools alone with oracle inputs | 12 |

How to read this:

- **The 50M and 151M models tie.** The intervals (about 0–30%) overlap almost completely. Lower
  pretraining loss did not raise the score.
- **The model uses the tools better than the 50M model** (40 vs 24 of 69 tool requests
  accepted), but more of its requests end in tool errors.
- **Most test families have no tool,** so calculate mode is capped near the tools-alone 12/69 for
  any model.

**Dev questions** (52 items, 15 families, both turns graded): 13 correct. Where a tool exists
the model gets 11 of 26; where none exists, 2 of 26.

![Dev questions by family](figures/dev_by_family.png)

**Reinforcement learning (GRPO) was tried on top of this model and did not help** (held-out
64 → 63 / 73, dev 13 → 12 / 52 at LR 1e-6; worse at 5e-6), so this SFT model is the release.

![GRPO rewards](figures/grpo_rewards.png)

## What works, and what doesn't

Checked through the application on 2026-12-22 (greedy, so the same answers every time on the
same hardware):

| Works | Fails |
|---|---|
| Gauge ↔ absolute pressure, °F → °C, molar mass, limiting reactant | Vacuum gauge readings (sign), temperature *differences* in °F, mixer/splitter/fraction questions in free text (it invents inputs) |
| Asking for a missing input instead of guessing | Reading the right field from a multi-value tool result |
| Short definitions it saw in fine-tuning (material balance, gauge vs absolute pressure, limiting reactant), refusing to invent plant data | Most other free-text explanations: fluent, often wrong or repetitive |
| Typed requests in calculate mode (the tool runs on exact inputs) | Grounded mode often quotes an off-topic passage (lexical retrieval) |

## Limitations

- Exact-match-only contamination check, a ~120-item benchmark, no document isolation in
  pretraining, 2,048-token context, single-sample greedy evaluation.
- The code needed to load and run the model is not published.

## License and attribution

The weights, configuration, tokenizer and this card are released under **Apache-2.0**. The
training data came from these sources, used under their licenses and credited here:

| Source | License |
|---|---|
| FineWeb-Edu (HuggingFaceFW), sample-10BT | ODC-By 1.0, plus Common Crawl terms of use |
| peS2o v2 (AI2 / Semantic Scholar) | ODC-By 1.0 |
| Wikipedia, English, 2023-11-01 dump (Wikimedia), chemistry-filtered | CC-BY-SA 3.0 |
| BIGPATENT (Sharma et al., 2019), CPC section C | CC-BY 4.0 |
| OpenWebMath | ODC-By 1.0, plus Common Crawl terms of use |
| RDKit, Cantera, Pyomo, IDAES (source and docs) | BSD-3-Clause |
| CoolProp, thermo, chemicals, fluids, ht (source and docs) | MIT |

The training text is not redistributed here, only the trained weights.

## Provenance

`provenance.json` records the SFT checkpoint hash, configs, tokenizer and shard-manifest
hashes and the git commit; `reference_logits.safetensors` lets a fresh process check that it
reproduces fixed-input logits (`python -m cheme_slm.inference.bundle --verify <dir>`).
