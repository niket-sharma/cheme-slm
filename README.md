# ChemE-SLM

A chemical-engineering small language model pretrained from scratch on a single 8 GB laptop
GPU (50M parameters; a 151M version is optional), with a local assistant. In the assistant
the user picks one of three modes:

- answer directly;
- answer from retrieved references, with citations;
- calculate through verified calculation tools.

**Status (2026-12-19):** gate G-B passes, **provisionally**. The model, the application and the
evaluation are built. The benchmark and the data licenses still need human sign-off
(`reports/human_items_review.md`). Nothing is published.

| | |
|---|---|
| Model | ChemE-SLM-50M: 50.6M parameters, 1.5B pretraining tokens (~15 GPU-hours), SFT on 3,900 verified conversations. See `MODEL_CARD.md` |
| Application | CLI and a local HTTP API (127.0.0.1): `direct`, `grounded` (BM25 over 298k chemistry Wikipedia passages, citations checked), `calculate` (allowlisted `chemverify` tools, generated code never executed). See `docs/local_demo.md` |
| Results | `reports/comparison.md`: on 69 held-out test items every model alone scores ≤ 9/69. Calculate mode gets 8/69 and never shows a model-computed number. Only 12/69 items have a tool at all. |

## Quick start

```bash
make sync                                                  # install (CUDA 12.8 wheels)
make check                                                 # lint + tests
uv run python -m cheme_slm.application.cli --demo mixer    # verified mixer balance
uv run python -m cheme_slm.api.main                        # local API on 127.0.0.1:8765
```

The release bundle (`artifacts/releases/t1`) and the retrieval index (`artifacts/retrieval/t1`)
are built locally; `docs/reproduction.md` has every command from raw data to the gate.

## Layout

| Path | What |
|---|---|
| `src/cheme_slm/model`, `train`, `inference` | decoder, trainer, KV-cache generation, bundles |
| `src/cheme_slm/data`, `tokenization` | fetch, dedup/split/decontamination, BPE, shards |
| `src/cheme_slm/chemverify` | units, stoichiometry, balances (the calculation tools) |
| `src/cheme_slm/posttrain` | SFT data builder and SFT |
| `src/cheme_slm/retrieval`, `application`, `api` | BM25, the three modes, CLI, HTTP API |
| `src/cheme_slm/evaluation`, `tools/release_gate.py` | benchmark schema, graders, comparison, gates |
| `evaluation/cheme` | the ChemE benchmark (dev/test split by family) |
| `reports/` | every run and evaluation report |

Plan and task status are in `TASKS.md`. Rules for coding agents are in `AGENTS.md`.
