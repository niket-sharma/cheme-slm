# Throughput and memory: t1_50m (F4-01)

- GPU: NVIDIA GeForce RTX 5070 Laptop GPU, 48, 1417 MHz, 3090 MHz, 12.88 W (start) → NVIDIA GeForce RTX 5070 Laptop GPU, 79, 2265 MHz, 3090 MHz, 48.96 W (end); name, temp °C, SM clock, max SM clock, power
- torch 2.11.0+cu128, BF16 autocast, FP32 params, SDPA; seq_len 2048, tokens/update 262,144; real shards (mixture phase ab)
- Benchmark wall time 19.6 min

## Search (fresh model per candidate; peak memory after the first optimizer step)

| micro-batch | loss path | peak alloc GiB | peak reserved GiB | tokens/s | status |
|---:|---|---:|---:|---:|---|
| 2 | plain | 4.57 | 4.95 | 28,207 | ok |
| 3 | plain | 6.57 | 7.24 | 29,093 | ok |
| 4 | plain | 8.58 | 9.47 | 8,734 | over 92% VRAM |
| 2 | chunk 4096 | 4.56 | 4.94 | 26,577 | ok |
| 3 | chunk 4096 | 5.39 | 5.99 | 21,342 | ok |
| 4 | chunk 4096 | 6.16 | 6.47 | 21,534 | ok |
| 6 | chunk 4096 | 7.76 | 8.57 | 9,041 | over 92% VRAM |

## Choice

- **micro_batch_size 3, plain CE**, gradient accumulation 43 micro-batches per update
- Steady state: **27,550 valid tokens/s** end to end over 85 updates; peak allocated 6.96 GiB, reserved 7.26 GiB of 7.93 GiB
- Achieved model compute ≈ 10.4 TFLOP/s (estimate: 379 MFLOP/token = 6N + causal attention; not an MFU)

## Predicted wall time

- Training: 1.50B tokens / 27,550 tok/s = **15.1 h**
- Held-out eval pass 31 s × 15 evaluations
- Checkpoint save 0.8 s (0.57 GiB) × ~31
- **Total ≈ 15.3 h** (overhead 8 min). A laptop GPU throttles with heat; treat this as a central estimate, not a bound.
## Decision recorded in the config (overrides the benchmark's automatic pick)

The search ranks candidates on two updates of a cool GPU. In steady state, micro-batch 3
averaged 27,550 tok/s, below micro-batch 2's 28,207 tok/s in the search, so its 3% search lead
does not survive. Micro-batch 3 also reserves 7.26 of 7.93 GiB (92%), which is fragile on a
15-hour run, and 262,144 / (3 × 2048) is not an integer (43 micro-batches = 264,192 tokens per
update). **`configs/t1_50m.yaml` uses micro_batch_size 2, plain CE**: 64 micro-batches per
update exactly, 4.95 GiB reserved. Chunked CE was slower at both sizes (26,577 and 21,342 tok/s).

Predicted T1 wall time at ~28,000 tok/s: 1.5B / 28,000 ≈ **14.9 h training + ~8 min
eval/checkpoint overhead ≈ 15 h**, i.e. two overnight sessions with one resume.
