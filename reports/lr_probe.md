# LR probe: lr_probe (F4-01)

- 30M valid tokens per run; warmup 3M, decay from 25.5M; min_lr = peak × 0.1; seed 1234, same data order for every run
- Held-out CE: first 256 validation rows per bucket; ranked by the phase-ab mixture-weighted mean
- This ranks the candidates only. A run this short cannot forecast the full run's loss.

| peak LR | weighted CE | cheme_reference | code | math | science | web | final train CE | tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0003125 | 6.1318 | 5.5143 | 6.8939 | 6.4435 | 5.9056 | 6.2742 | 5.9442 | 17,718 |
| 0.000625 | 6.1560 | 5.5263 | 6.8968 | 6.4848 | 5.9342 | 6.2968 | 5.9659 | 26,907 |
| 0.00125 | 6.2899 | 5.6619 | 7.1042 | 6.6433 | 6.0527 | 6.4278 | 6.0948 | 27,096 |
| 0.0025 | 6.4541 | 5.7896 | 7.2614 | 6.8431 | 6.1958 | 6.6036 | 6.2475 | 26,831 |
| 0.005 | 7.1281 | 6.4566 | 7.9999 | 7.4734 | 6.8608 | 7.2893 | 6.9290 | 27,136 |

**Chosen peak LR: 0.0003125**
