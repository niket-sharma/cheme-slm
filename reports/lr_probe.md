# LR probe: lr_probe (F4-01)

- 30M valid tokens per run; warmup 3M, decay from 25.5M; min_lr = peak × 0.1; seed 1234, same data order for every run
- Held-out CE: first 256 validation rows per bucket; ranked by the phase-ab mixture-weighted mean
- This ranks the candidates only. A run this short cannot forecast the full run's loss.

| peak LR | weighted CE | cheme_reference | code | math | science | web | final train CE | tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00015625 | 6.3826 | 5.7790 | 7.1457 | 6.6933 | 6.1736 | 6.5136 | 6.2011 | 26,378 |
| 0.0003125 | 6.1318 | 5.5143 | 6.8939 | 6.4435 | 5.9056 | 6.2742 | 5.9442 | 17,718 |
| 0.000625 | 6.1560 | 5.5263 | 6.8968 | 6.4848 | 5.9342 | 6.2968 | 5.9659 | 26,907 |
| 0.00125 | 6.2899 | 5.6619 | 7.1042 | 6.6433 | 6.0527 | 6.4278 | 6.0948 | 27,096 |
| 0.0025 | 6.4541 | 5.7896 | 7.2614 | 6.8431 | 6.1958 | 6.6036 | 6.2475 | 26,831 |
| 0.005 | 7.1281 | 6.4566 | 7.9999 | 7.4734 | 6.8608 | 7.2893 | 6.9290 | 27,136 |

**Chosen peak LR: 0.0003125**
## Decision (2026-12-18)

- The centre candidate 2.5e-3 and both of its ×/÷2 neighbours lost, so lower LRs were added
  until the optimum was bracketed: 1.5625e-4 (6.383) > **3.125e-4 (6.132)** < 6.25e-4 (6.156).
- `configs/t1_50m.yaml` uses **peak_lr 3.125e-4, min_lr 3.125e-5**. Retry LR if T1 plateaus or
  spikes in the stable phase: 1.5625e-4 (plan F4-01: the next-lower probe LR, not a new sweep).
- Reference: the unigram CE of these held-out rows (their empirical entropy) is 7.213 weighted.
  The 5e-3 run (7.128) barely cleared it: with only 11 warmup updates the high LRs stalled near
  the unigram plateau. T1 warms up over 190 updates, so this probe may understate the best LR
  for the full run; it only ranks candidates under the probe's schedule.
- The 3.125e-4 run's tok/s (17,718) is low because it was resumed after a crash; the others
  ran at ~26–27k tok/s, consistent with `reports/performance.md`.
- Predicted T1 wall time: ~15 h at ~28k tok/s (two nights with one resume).
