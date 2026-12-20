# LR probe: lr_probe_t2 (F4-01)

- 20M valid tokens per run; warmup 2M, decay from 17.0M; min_lr = peak × 0.1; seed 1234, same data order for every run
- Held-out CE: first 256 validation rows per bucket; ranked by the phase-ab mixture-weighted mean
- This ranks the candidates only. A run this short cannot forecast the full run's loss.

| peak LR | weighted CE | cheme_reference | code | math | science | web | final train CE | tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00015625 | 6.5011 | 5.9788 | 7.4662 | 6.8579 | 6.2928 | 6.6164 | 6.5214 | 12,388 |
| 0.0003125 | 6.4884 | 5.9482 | 7.3964 | 6.8544 | 6.2710 | 6.6109 | 6.5030 | 12,327 |
| 0.000625 | 6.6910 | 6.1658 | 7.6008 | 7.0092 | 6.4911 | 6.8110 | 6.7043 | 12,410 |
| 0.0015 | 6.6319 | 6.1021 | 7.6310 | 6.9583 | 6.4097 | 6.7604 | 6.6360 | 12,303 |

**Chosen peak LR: 0.0003125**
