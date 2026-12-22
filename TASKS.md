# Task status

Cards are defined in `plan/fast-plan-cheme-slm.md` §5. A card is **done** only when its Done
command exits zero. Update this file at the end of every session.

| Card | Title | Kind | Status | Notes |
|---|---|---|---|---|
| F0-01 | Repo, configs and environment probe | build | done | 2026-11-15; torch 2.11.0+cu128, sm_120 probe green |
| F1-01 | Benchmark schema, seed items and graders | review | done | 2026-12-13; 41 agent-drafted items / 16 families, all `reviewed: false` → human review pending |
| F1-02 | Minimal verifier and tools | build | done | 2026-12-13; units (gauge/abs, T vs ΔT, basis), stoichiometry, mixer/splitter/reactor; 33 hand-worked tests |
| F1-03 | Grow the benchmark to 120+ | review | in review | 2026-12-19; 80 agent-drafted candidates (drafts/f1_03_candidates.py) → 121 items / 27 families (dev 52, test 69), all `reviewed: false`; 41 seed answers independently re-checked, no errors; **human review needed** (reports/human_items_review.md) |
| F2-01 | Decoder | build | done | 2026-11-15; T1/T2 counts exact; T1 mb=4 fp32-logits peak 6.9 GiB → chunked CE needed |
| F2-02 | Trainer, loss, checkpoints | build | done | 2026-11-15; chunked CE (checkpointed) parity-tested; resume exact on CPU; overfit 6.2→0.002 |
| F2-03 | Generation with KV cache | build | done | 2026-11-15 |
| F3-01 | Sources, licenses, bounded fetch | review | done | 2026-11-15; full fetch completed 2026-12-13; license sign-off pending |
| F3-02 | Dedup, grouped split, contamination check | build | done | 2026-12-13; ~2.78B train tok; planted audit 100%; pool short on code (23M vs 270M), wiki, math — see F3-01 |
| F3-03 | Train and freeze the tokenizer | review | done | 2026-12-13; FROZEN hash 877fa75f…; round-trip 100%; English 0.90× Llama-2-32k tokens/byte; awaiting your sign-off |
| F3-04 | Shards and loader | build | done | 2026-12-13; 2.57B train tok, 34 shards; T1 code weight cut to 3%/5% (1.6 passes); 64 row cursors; docs/data_samples.md |
| F4-01 | Throughput benchmark and LR probe | run | done | 2026-12-18; mb=2 plain CE, ~28k tok/s; probe bracketed (6 LRs): peak_lr 3.125e-4, retry 1.5625e-4; unigram ref 7.213 |
| F4-02 | T1 pretraining run → G-A | run | done | 2026-12-19; **G-A PASS**; 1.5B tok, 5723 updates (one auto-resume at the 20 h cap); held-out CE 3.087 vs unigram 7.213; reports/t1.md |
| F5-01 | SFT data and run | review | done | 2026-12-19; 3,702 verified conversations (cheme-chat-v1); 1e-4 × 1.5 ep; SFT val CE 2.94→0.41, pretrain CE +0.24; dev calculate 7/28 (base 0/28); **review pending**: 22 agent-drafted seed convs + data sample |
| F5-02 | Model bundle | build | done | 2026-12-19; artifacts/releases/t1 (safetensors fp32, tokenizer, chat template, gen defaults, checksums); fresh-process CPU logits diff 0.0 (atol 1e-4); greedy answers loop and direct mode over-applies the calculation refusal → F7-01 failure examples |
| F5-03 | Decoding and SFT-data fixes (added, not in plan) | review | done | 2026-12-19; SFT v2 (method_concept, component-flow phrasings, label-first citations) + no_repeat_ngram 20 + service checks for invented inputs / mislabelled components; dev probe: grounded e2e ok 11→37/40, held-out redirect leak 6→2/12, dev 6→8/28, missing-input 18→16/20 (rule exception, see reports/f5_03.md); bundle t1 = v2, v1 kept at t1_v1 |
| F6-01 | Retrieval, tools and the three modes | build | done | 2026-12-19; BM25 over chemistry Wikipedia (298k chunks, artifacts/retrieval/t1); citation/number/support checks + template fallbacks; injection test; real-model demos: grounded cites wrong [S#] label, calc explanations mostly fall back, mixer NL → missing_data |
| F6-02 | CLI and local API | build | done | 2026-12-19; stdlib HTTP on 127.0.0.1 (health, model-info, /v1/answer), one model worker, body limit 413, queue 503, timeout 504, JSONL log (prompts off by default); CLI demos check value/unit/residual; docs/local_demo.md |
| F7-01 | Evaluation, comparison and release → G-B | review | done (provisional) | 2026-12-20; 69 test items × 9 systems (base, SFT, 3 app modes, tools-only, SmolLM-135M base/instruct, Qwen3-0.6B), family-cluster bootstrap; app calculate 8/69, Qwen3 9/69, models alone ≤ 3/69; gate `assistant` PASS, provisional: benchmark unreviewed (F1-03) + license sign-off; MODEL_CARD.md, docs/reproduction.md |
| F8-01 | T2 run | run | done | Colab Pro A100, finished 2026-12-21 (commit 5ab6134, mb 2, plain CE, ~82k tok/s): 3,500,146,688 tokens / 13352 updates; `scale` gate PASS on Colab: weighted held-out CE 2.745 (unigram 7.234); T2 below T1 on every bucket (cheme_reference 1.887 vs 2.180, code 2.240 vs 2.584, math 2.815 vs 3.180, science 2.433 vs 2.775, web 3.056 vs 3.464); reload logits max |Δ| 0. Imported with `tools.import_run` 2026-12-22 (laptop attempt kept as runs/t2_replaced). Greedy samples still repeat themselves (base model, before SFT) |
| F8-02 | T2 SFT, bundle and re-evaluation | run | done | 2026-12-22 on the laptop GPU (scripts/f8_02.sh, 48 min): SFT 54 updates, val CE 2.865→0.356, dev calculate 13/52 (reports/t2_sft.md); bundle artifacts/releases/t2 (ChemE-SLM-151M-SFT@255f63162a1c) verified in a fresh process; reports/comparison.md test (69, provisional): t2_app_calculate 6/69 vs T1 app_calculate 8/69 (CIs overlap: no measurable gain), more valid tool requests (40 vs 24/69) but more tool errors; t2_base 3/69 = T1 base; t2_sft 1/69 vs 2/69; T1 rows unchanged |
| F8-03 | Demo web page (added, not in plan) | build | done | 2026-12-21; `GET /` on the local API, one self-contained file; checked in Chromium with the T1 model in all three modes; docs/local_demo.md |
| F9-01 | GRPO with verifiable rewards (T2 calculate turn; added 2026-12-22, user asked) | build+run | running | posttrain/grpo.py, configs/t2_grpo.yaml (budget t2_grpo), tests/test_grpo.py; SFT start point already 64/73 correct + 19/19 missing-input on held-out template prompts (greedy), so gains must come from transfer to benchmark wording |
