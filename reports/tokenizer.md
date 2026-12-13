# Tokenizer evaluation (F3-03)

- Tokenizer: `artifacts/tokenizer`, hash `877fa75fecd8afc122aac1a8ffa8dc6b502c540b6b44a355fd316105192609b0`
- Vocabulary: 32,768 (256 byte symbols, 46 special tokens incl. 32 reserved)
- Trained on 539 MB sampled from the **train split only** (weights {'cheme_reference': 0.12, 'code': 0.1, 'math': 0.1, 'science': 0.18, 'web': 0.5}), tokenizers 0.23.3
- Loaded fresh from disk in this process; special-token matching disabled.

## Round-trip (hard gate)

| Set | Docs | Bytes | Failures | Special-id leaks |
|---|---:|---:|---:|---:|
| general_english | 445 | 2,001,630 | 0 | 0 |
| cheme_prose | 264 | 6,060,126 | 0 | 0 |
| math | 246 | 2,002,541 | 0 | 0 |
| code | 289 | 1,341,456 | 0 | 0 |
| equations_units | 20 | 1,123 | 0 | 0 |
| tables | 5 | 575 | 0 | 0 |
| stream_records | 5 | 422 | 0 | 0 |
| edge_cases | 18 | 1,352 | 0 | 0 |

Per-digit check: 0 vocabulary entries combine a digit with other characters.

## Compression: tokens per UTF-8 byte (lower is better)

| Set | Bytes | **ours** | llama2-32k (TinyLlama v1.1) | gpt2-50k | ours / fair ref |
|---|---:|---:|---:|---:|---:|
| general_english | 2,001,630 | **0.2216** | 0.2468 | 0.2159 | 0.898 |
| cheme_prose | 6,060,126 | **0.2366** | 0.2807 | 0.2544 | 0.843 |
| math | 2,002,541 | **0.2643** | 0.2840 | 0.2641 | 0.931 |
| code | 1,341,456 | **0.3077** | 0.3523 | 0.3536 | 0.873 |
| equations_units | 1,123 | **0.6020** | 0.6420 | 0.5877 | 0.938 |
| tables | 575 | **0.7983** | 0.8174 | 0.6122 | 0.977 |
| stream_records | 422 | **0.6137** | 0.6588 | 0.5450 | 0.932 |
| edge_cases | 1,352 | **0.5015** | 0.4053 | 0.3891 | 1.237 |

## Tokens per engineering expression

Mean over 20 expressions: **ours 33.8**, llama2-32k (TinyLlama v1.1) 36.0, gpt2-50k 33.0

Examples (pieces separated by ·):

- `ΔH°rxn = −285.8 kJ/mol at 298.15 K` → `Δ · H · ° · rxn ·  = ·  − · 2 · 8 · 5 · . · 8 ·  kJ · /mol ·  at ·   · 2 · 9 · 8 · . · 1 · 5 ·  K`
- `Re = ρvD/μ = (998 kg/m³)(2.1 m/s)(0.05 m)/(1.0×10⁻³ Pa·s) ≈ 1.05×10⁵` → `Re ·  = ·  ρ · v · D · / · μ ·  = ·  ( · 9 · 9 · 8 ·  kg · /m · ³ · )( · 2 · . · 1 ·  m · /s · )( · 0 · . · 0 · 5 ·  m · )/( · 1 · . · 0 · × · 1 · 0 · � · � · ³ ·  Pa · · · s · ) ·  ≈ ·   · 1 · . · 0 · 5 · × · 1 · 0 · � · �`
- `Q = U·A·ΔT_lm = 500 W/(m²·K) × 10 m² × 40 K = 200 kW` → `Q ·  = ·  U · · · A · · · Δ · T · _l · m ·  = ·   · 5 · 0 · 0 ·  W · /( · m · ² · · · K · ) ·  × ·   · 1 · 0 ·  m · ² ·  × ·   · 4 · 0 ·  K ·  = ·   · 2 · 0 · 0 ·  kW`
- `PV = nRT, R = 8.314 J/(mol·K) = 0.08206 L·atm/(mol·K)` → `PV ·  = ·  n · RT · , ·  R ·  = ·   · 8 · . · 3 · 1 · 4 ·  J · /( · mol · · · K · ) ·  = ·   · 0 · . · 0 · 8 · 2 · 0 · 6 ·  L · · · at · m · /( · mol · · · K · )`

## Review trigger (not a gate)

General-English tokens/byte is 0.898× the llama2-32k (TinyLlama v1.1) reference (trigger 1.1): no rebalance needed.

## Result: PASS
