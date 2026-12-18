# Task status

Cards are defined in `plan/fast-plan-cheme-slm.md` §5. A card is **done** only when its Done
command exits zero. Update this file at the end of every session.

| Card | Title | Kind | Status | Notes |
|---|---|---|---|---|
| F0-01 | Repo, configs and environment probe | build | done | 2026-11-15; torch 2.11.0+cu128, sm_120 probe green |
| F1-01 | Benchmark schema, seed items and graders | review | done | 2026-12-13; 41 agent-drafted items / 16 families, all `reviewed: false` → human review pending |
| F1-02 | Minimal verifier and tools | build | done | 2026-12-13; units (gauge/abs, T vs ΔT, basis), stoichiometry, mixer/splitter/reactor; 33 hand-worked tests |
| F1-03 | Grow the benchmark to 120+ | review | todo | human, parallel |
| F2-01 | Decoder | build | done | 2026-11-15; T1/T2 counts exact; T1 mb=4 fp32-logits peak 6.9 GiB → chunked CE needed |
| F2-02 | Trainer, loss, checkpoints | build | done | 2026-11-15; chunked CE (checkpointed) parity-tested; resume exact on CPU; overfit 6.2→0.002 |
| F2-03 | Generation with KV cache | build | done | 2026-11-15 |
| F3-01 | Sources, licenses, bounded fetch | review | done | 2026-11-15; full fetch completed 2026-12-13; license sign-off pending |
| F3-02 | Dedup, grouped split, contamination check | build | done | 2026-12-13; ~2.78B train tok; planted audit 100%; pool short on code (23M vs 270M), wiki, math — see F3-01 |
| F3-03 | Train and freeze the tokenizer | review | done | 2026-12-13; FROZEN hash 877fa75f…; round-trip 100%; English 0.90× Llama-2-32k tokens/byte; awaiting your sign-off |
| F3-04 | Shards and loader | build | done | 2026-12-13; 2.57B train tok, 34 shards; T1 code weight cut to 3%/5% (1.6 passes); 64 row cursors; docs/data_samples.md |
| F4-01 | Throughput benchmark and LR probe | run | done | 2026-12-18; mb=2 plain CE, ~28k tok/s; probe bracketed (6 LRs): peak_lr 3.125e-4, retry 1.5625e-4; unigram ref 7.213 |
| F4-02 | T1 pretraining run → G-A | run | in progress | 2026-12-18; gate tool + periodic eval done; T1 started 2026-12-18 (~15 h); resume: `uv run python -m cheme_slm.train.cli --config configs/t1_50m.yaml --run-dir runs/t1 --resume` |
| F5-01 | SFT data and run | review | todo | |
| F5-02 | Model bundle | build | todo | |
| F6-01 | Retrieval, tools and the three modes | build | todo | |
| F6-02 | CLI and local API | build | todo | |
| F7-01 | Evaluation, comparison and release → G-B | review | todo | |
| F8-01 | T2 run | run | todo | optional |
| F8-02 | T2 SFT, bundle and re-evaluation | run | todo | optional |
