# Reproducing ChemE-SLM-50M

Every step is one command, run in this order. Each card's command is its **Done** command from
the fast plan, and a card is done only when that command exits zero. Times are for the
reference laptop: RTX 5060-class GPU with 8 GB, WSL2, CUDA 12.8.

Nothing here uploads anything. Downloads come only from the pinned dataset revisions in
`configs/sources.yaml` and, for the F7-01 comparison only, the pinned reference models in
`configs/comparison.yaml`.

## 0. Environment (F0-01)

```bash
make sync                      # uv sync --extra dev --extra cu128 --extra eval
make check                     # lint + all tests (~30 s)
make env                       # GPU probe
```

`make sync-cpu` installs CPU wheels (CI). The `eval` extra (`transformers`) is needed only for
the reference models in F7-01.

## 1. Benchmark and tools (F1)

```bash
uv run python -m cheme_slm.evaluation.validate evaluation/cheme                       # F1-01
uv run pytest tests/test_chemverify.py -q                                               # F1-02
uv run python -m cheme_slm.evaluation.validate evaluation/cheme \
    --min-items 120 --min-families 15 --require-reviewed                                # F1-03 (human review)
```

## 2. Data (F3), about 4–6 h, mostly download

```bash
uv run python -m cheme_slm.data.sources --validate configs/sources.yaml
uv run python -m cheme_slm.data.fetch --config configs/sources.yaml                     # bounded fetch
uv run python -m cheme_slm.data.split --config configs/sources.yaml \
    --audit reports/data_audit.json --fail-on-leakage                                   # dedup, split, decontaminate
uv run python -m cheme_slm.tokenization.train_bpe --config configs/sources.yaml         # tokenizer (frozen: check the hash)
uv run python -m cheme_slm.tokenization.evaluate --out reports/tokenizer.md
uv run python -m cheme_slm.data.shards --build --config configs/sources.yaml
```

The tokenizer is frozen. A rebuilt tokenizer must hash to `877fa75f…` (`reports/tokenizer.md`).
If it doesn't, everything downstream differs.

## 3. Pretraining (F4), about 15 h of GPU time

```bash
uv run python -m cheme_slm.tools.benchmark --config configs/t1_50m.yaml --minutes 20 \
    --out reports/performance.md
uv run python -m cheme_slm.train.cli --config configs/lr_probe.yaml --mode sweep
uv run python -m cheme_slm.train.cli --config configs/t1_50m.yaml --run-dir runs/t1      # resumes on restart
uv run python -m cheme_slm.tools.release_gate --stage model --run-dir runs/t1 --out reports/t1.md
```

1.5B tokens, 5,723 updates. Held-out CE was 3.087 against a unigram baseline of 7.213.

## 4. SFT and bundle (F5), about 10 min

```bash
uv run python -m cheme_slm.posttrain.build_sft --config configs/sft_data_v2.yaml        # 3,900 verified conversations
uv run python -m cheme_slm.posttrain.sft --config configs/t1_sft_v2.yaml
uv run python -m cheme_slm.inference.bundle --config configs/release_t1.yaml            # artifacts/releases/t1
uv run python -m cheme_slm.inference.bundle --verify artifacts/releases/t1
```

`configs/sft_data.yaml` / `configs/t1_sft.yaml` reproduce the earlier v1 SFT run (F5-01).
`reports/f5_03.md` explains why v2 replaced it.

## 5. Application (F6), about 1 min

```bash
uv run python -m cheme_slm.retrieval.ingest --config configs/application.yaml           # BM25 index, ~20 s
uv run python -m cheme_slm.application.cli --demo mixer
uv run python -m cheme_slm.api.main --config configs/api.yaml                           # http://127.0.0.1:8765
```

See `docs/local_demo.md`.

## 6. Evaluation and gate (F7-01), about 15 min

```bash
uv run python -m cheme_slm.evaluation.application --config configs/comparison.yaml \
    --out reports/comparison.md
uv run python -m cheme_slm.tools.release_gate --stage assistant --run-dir runs/t1 \
    --out reports/release.json
```

The comparison downloads the pinned reference models (about 1.6 GB) into the Hugging Face
cache on first use.

## Determinism

- **Pretraining and SFT:** seeds are fixed in the configs, and data order is deterministic
  (row cursors and per-epoch shuffles). Bitwise reproduction across GPUs is not expected
  because CUDA kernels are nondeterministic. Resume on the same machine is exact (tested on
  CPU).
- **Evaluation:** greedy decoding, so it is deterministic for a given bundle and device up to
  kernel nondeterminism. The bundle's fixed-input logits reproduce to within 1e-4 in a fresh
  process (`bundle --verify`).
- **Records:** every artifact records its provenance hashes (config, tokenizer, shard manifest,
  git commit) in its checkpoint, bundle `provenance.json` or report.
