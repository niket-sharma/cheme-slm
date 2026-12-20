# Model card: ChemE-SLM-50M-SFT-v2

**Status: local research artifact. Not published.** The training-data license sign-off and the
human review of the evaluation benchmark are both pending. Every result below is
**provisional** (see "Evaluation").

## Model

| | |
|---|---|
| Architecture | Decoder-only transformer: 12 layers, width 512, 8 query / 2 KV heads (GQA), head dim 64, SwiGLU FFN 1408, RoPE, QK-norm, RMSNorm, tied embeddings |
| Parameters | 50,608,128 |
| Context | 2,048 tokens |
| Tokenizer | Byte-level BPE, 32,768 tokens, digits split singly, frozen (SHA-256 `877fa75f…`) |
| Pretraining | 1.5B tokens from scratch (`configs/t1_50m.yaml`): web 50%, science 20%, ChemE reference 10%, code 10%, math 10%, reweighted in the final 15%. ~15 h on one 8 GB laptop GPU. |
| Post-training | Full SFT on 3,900 verified conversations in the `cheme-chat-v1` chat format (`configs/t1_sft_v2.yaml`), loss on assistant tokens only |
| Weights | `artifacts/releases/t1/model.safetensors` (float32), checkpoint SHA-256 `65fcc595…` |
| Decoding | Greedy; no-repeat 20-gram (`generation_config.json`) |

**Held-out pretraining CE** is 3.087 nats/token, against 7.213 for a unigram model on the same
rows (gate `model`, `reports/t1.md`). Per bucket:

| Bucket | CE (nats/token) |
|---|---:|
| ChemE reference | 2.18 |
| Code | 2.58 |
| Science | 2.78 |
| Math | 3.18 |
| Web | 3.46 |

## Intended use

A learning project: a small domain model trained end to end on one consumer GPU, wrapped in an
application that keeps the model away from the arithmetic. The application has three
user-chosen modes:

- **direct:** the model answers on its own.
- **grounded:** the model answers from retrieved Wikipedia passages and must cite them.
- **calculate:** a typed or model-written request goes through allowlisted, verified
  calculation tools. Generated code is never executed.

**Not for engineering decisions.** Free-text answers are often fluent but wrong. Use the numbers
from calculate mode with typed requests (computed by `chemverify`, not by the model). Treat
everything else as a demonstration.

## Training data

All sources are open and license-recorded (`DATA_LICENSES.md`, `configs/sources.yaml`):

| Source | License |
|---|---|
| FineWeb-Edu | ODC-By |
| peS2o | ODC-By |
| Wikipedia, chemistry-filtered | CC-BY-SA 3.0 |
| BIGPATENT, CPC section C | CC-BY-4.0 |
| OpenWebMath | ODC-By |
| Permissively licensed ChemE Python libraries (RDKit, Cantera, CoolProp, thermo/chemicals/fluids/ht, Pyomo, IDAES) | BSD-3-Clause / MIT |

- **Benchmark removal:** pretraining documents with a normalized exact match of a benchmark
  question or answer were removed (F3-02).
- **No proprietary or employer data.**
- **SFT data:** template-generated, with every number verified by `chemverify`, plus 22
  hand-drafted seed conversations and 13 method answers. The seeds and method answers were
  written by a coding agent and await human review (`reports/human_items_review.md`).

## Evaluation (F7-01, `reports/comparison.md`)

**Test set:** the frozen test families of the ChemE benchmark, 69 items: 57 numeric and 12
"decline" items whose right answer is `missing_data`, `infeasible` or `inconsistent`.

**Method:**

- Greedy decoding, the same items and the same grader for every row.
- Intervals are 95% family-cluster bootstrap over the 12 test families.
- No perplexity is compared across tokenizers.

**Provisional:** the test items are agent-drafted and not yet human-reviewed.

| System | Correct | 95% CI |
|---|---:|---:|
| ChemE-SLM-50M base (plain prompt) | 3/69 | 0–11% |
| SmolLM-135M base (plain prompt) | 2/69 | 0–7% |
| ChemE-SLM-50M SFT, model only | 2/69 | 0–7% |
| SmolLM-135M-Instruct | 1/69 | 0–5% |
| Qwen3-0.6B (non-thinking) | 9/69 | 3–28% |
| Application, direct | 1/69 | 0–5% |
| Application, grounded | 0/69 | – |
| **Application, calculate** (model writes the tool request) | **8/69** | 0–30% |
| Tools only (oracle requests, no model) | 12/69 | 0–43% |

How to read this:

- **Without tools, every model is near zero on multi-step engineering numerics.** That includes
  a 12× larger general model. The 50M model is not expected to compute an LMTD or an NPSH, and
  it doesn't.
- **Calculate mode is where the 50M model is useful**, and only where a tool exists. It scores
  6/6 on molar masses and 1 each on Antoine and pump-power items. Its tool requests were
  accepted 24/69 times. The two allowlisted tool families cover 12/69 test items. On the
  remaining test families (heat transfer, fluids, VLE, kinetics, dilution) no tool exists, so
  the application can only decline or show an error.
- **Calculate mode never shows a model-computed number.** Every number shown came from a tool,
  or the request was rejected with an error code: 43 malformed or invented requests, 8 tool
  errors. That is by design, but it isn't accuracy.
- **Grounded mode is the wrong tool for this benchmark.** These are calculation questions, and
  68/69 retrieved no passage above the relevance thresholds.
- **Qwen3-0.6B often answers `FINAL: missing_data` when the data is there** (26 items). The
  shared instruction lists the decline options. Thinking mode or another prompt would likely
  score higher. The prompt was fixed before the run and was not tuned on test results.
- **Retrieval recall proxy:** 300/300 article-title queries find their own article. That is an
  upper-end proxy, not recall on real questions.

Release gate `assistant`: **PASS (provisional)** (`reports/release.json`). It checks that the
four demo paths work, that the calculate demo's balance residual is ≤ 1e-9, and that the
comparison table has denominators.

## Known limitations and failure modes

- **Fluent but often factually wrong prose in direct mode.** For example, the demo question
  "Explain a steady-state material balance." gets an answer about temperature intervals plus a
  redirect to calculate mode.
- **Grounded answers are faithful to their cited passage, not necessarily relevant.** For
  example, "What is a mass balance?" is answered from an article about an *ice mass balance
  buoy*. Lexical retrieval cannot detect off-topic questions.
- **Calculate-mode explanations often fail validation.** For example, a number is attributed to
  the wrong component. The verified result is then shown through a fixed template.
- **Repetition loops** persist in long free-text answers. No-repeat 20-gram decoding only stops
  runaway output.
- **Fast-track limits:**
  - exact-match-only contamination check;
  - a ~120-item benchmark;
  - no document isolation in pretraining;
  - a 2,048-token context;
  - single-sample greedy evaluation.

## Provenance and reproduction

- `artifacts/releases/t1/provenance.json` records the checkpoint, configs, tokenizer, shard
  manifest, SFT data hashes and git commit.
- `docs/reproduction.md` lists every command in order.
- `uv run python -m cheme_slm.inference.bundle --verify artifacts/releases/t1` reproduces
  fixed-input logits in a fresh process.

## License

Code: see the repository. Model weights: no license has been chosen, and they are not
distributed. Publishing is a separate decision that waits on the data-license sign-off. Any
redistribution of the retrieval index must keep Wikipedia's CC-BY-SA terms.
