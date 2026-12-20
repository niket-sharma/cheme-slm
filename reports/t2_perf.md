# Throughput and memory: t2_151m (F4-01)

- GPU: NVIDIA GeForce RTX 5070 Laptop GPU, 46, 1417 MHz, 3090 MHz, 12.83 W (start) → NVIDIA GeForce RTX 5070 Laptop GPU, 76, 2445 MHz, 3090 MHz, 93.01 W (end); name, temp °C, SM clock, max SM clock, power
- torch 2.11.0+cu128, BF16 autocast, FP32 params, SDPA; seq_len 2048, tokens/update 262,144; real shards (mixture phase ab)
- Benchmark wall time 19.6 min

## Search (fresh model per candidate; peak memory after the first optimizer step)

| micro-batch | loss path | peak alloc GiB | peak reserved GiB | tokens/s | status |
|---:|---|---:|---:|---:|---|
| 1 | plain | 4.65 | 4.90 | 13,143 | ok |
| 2 | plain | 7.82 | 8.38 | 4,136 | over 92% VRAM |
| 1 | chunk 4096 | 4.65 | 4.90 | 13,177 | ok |
| 2 | chunk 4096 | 7.82 | 8.38 | 4,072 | over 92% VRAM |

## Choice

- **micro_batch_size 1, chunked CE (4096 positions)**, gradient accumulation 128 micro-batches per update
- Steady state: **13,054 valid tokens/s** end to end over 33 updates; peak allocated 5.76 GiB, reserved 5.97 GiB of 7.93 GiB
- Achieved model compute ≈ 14.3 TFLOP/s (estimate: 1095 MFLOP/token = 6N + causal attention; not an MFU)

## Predicted wall time

- Training: 5.00B tokens / 13,054 tok/s = **106.4 h**
- Held-out eval pass 66 s × 20 evaluations
- Checkpoint save 2.1 s (1.69 GiB) × ~213
- **Total ≈ 106.9 h** (overhead 30 min). A laptop GPU throttles with heat; treat this as a central estimate, not a bound.
