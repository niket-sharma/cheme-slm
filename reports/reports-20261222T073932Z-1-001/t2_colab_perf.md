# Throughput and memory: t2_151m_colab (F4-01)

- GPU: NVIDIA L4, 38, 210 MHz, 2040 MHz, 16.26 W (start) → NVIDIA L4, 77, 1485 MHz, 2040 MHz, 68.54 W (end); name, temp °C, SM clock, max SM clock, power
- torch 2.11.0+cu128, BF16 autocast, FP32 params, SDPA; seq_len 2048, tokens/update 262,144; real shards (mixture phase ab)
- Benchmark wall time 9.7 min

## Search (fresh model per candidate; peak memory after the first optimizer step)

| micro-batch | loss path | peak alloc GiB | peak reserved GiB | tokens/s | status |
|---:|---|---:|---:|---:|---|
| 1 | plain | 4.65 | 4.90 | 14,045 | ok |
| 2 | plain | 7.83 | 8.37 | 14,314 | ok |
| 3 | plain | 10.99 | 11.45 | 13,493 | ok |
| 4 | plain | 14.21 | 14.78 | 12,947 | ok |
| 6 | plain | 20.55 | 21.61 | — | oom |

## Choice

- **micro_batch_size 2, plain CE**, gradient accumulation 64 micro-batches per update
- Steady state: **14,198 valid tokens/s** end to end over 12 updates; peak allocated 8.94 GiB, reserved 9.37 GiB of 22.03 GiB
- Achieved model compute ≈ 15.5 TFLOP/s (estimate: 1095 MFLOP/token = 6N + causal attention; not an MFU)

## Predicted wall time

- Training: 3.50B tokens / 14,198 tok/s = **68.5 h**
- Held-out eval pass 58 s × 14 evaluations
- Checkpoint save 9.7 s (1.69 GiB) × ~137
- **Total ≈ 69.1 h** (overhead 36 min). A laptop GPU throttles with heat; treat this as a central estimate, not a bound.
