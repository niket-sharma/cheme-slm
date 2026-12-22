# ChemE-SLM comparison (F7-01)

> **Provisional.** 69 of 69 test items are agent-drafted and not yet human-reviewed (F1-03). Rerun after review; the numbers may move.

- Suite: `evaluation/cheme` split **test**: 69 items (57 numeric, 12 label) in 12 families, frozen and never used for tuning.
- Generated 2026-12-22T08:17:06+00:00 on `cuda` at commit `393607a81523`. Greedy decoding; same items, same grader for every row.
- Intervals: 95% family-cluster bootstrap (2000 resamples of the 12 families).
- No cross-tokenizer perplexity is compared anywhere.

## Results

| System | Kind | Correct | Accuracy | 95% CI | Numeric | Decline (label) | Median latency |
|---|---|---:|---:|---:|---:|---:|---:|
| `base` | model | 3/69 | 4.3% | 0.0–11.3% | 3/57 | 0/12 | 2.66 s |
| `t2_base` | model | 3/69 | 4.3% | 0.0–11.3% | 3/57 | 0/12 | 4.48 s |
| `smollm-135m` | model | 2/69 | 2.9% | 0.0–6.9% | 2/57 | 0/12 | 9.84 s |
| `sft` | model | 2/69 | 2.9% | 0.0–7.4% | 1/57 | 1/12 | 0.49 s |
| `t2_sft` | model | 1/69 | 1.4% | 0.0–4.2% | 0/57 | 1/12 | 0.86 s |
| `smollm-135m-instruct` | model | 1/69 | 1.4% | 0.0–4.5% | 1/57 | 0/12 | 9.34 s |
| `qwen3-0.6b` | model | 9/69 | 13.0% | 2.8–27.9% | 5/57 | 4/12 | 0.82 s |
| `app_direct` | system | 1/69 | 1.4% | 0.0–4.5% | 1/57 | 0/12 | 0.55 s |
| `t2_app_direct` | system | 1/69 | 1.4% | 0.0–4.2% | 1/57 | 0/12 | 0.71 s |
| `app_grounded` | system | 0/69 | 0.0% | 0.0–0.0% | 0/57 | 0/12 | 0.00 s |
| `t2_app_grounded` | system | 0/69 | 0.0% | 0.0–0.0% | 0/57 | 0/12 | 0.00 s |
| `app_calculate` | system | 8/69 | 11.6% | 0.0–30.4% | 6/57 | 2/12 | 0.81 s |
| `t2_app_calculate` | system | 6/69 | 8.7% | 0.0–26.9% | 6/57 | 0/12 | 1.00 s |
| `tools_only` | system | 12/69 | 17.4% | 0.0–42.9% | 12/57 | 0/12 | 0.00 s |

*Model* rows are a model on its own; *system* rows add the application's retrieval, tools, validation and fallbacks. Decline = items whose right answer is `missing_data`, `infeasible` or `inconsistent`.

### Systems

- `base`: checkpoint `runs/t1/step_00005723.pt`, updates `5723`
- `t2_base`: checkpoint `runs/t2/step_00013352.pt`, updates `13352`
- `smollm-135m`: repo `HuggingFaceTB/SmolLM-135M`, revision `1d461723eec654e65efdc40cf49301c89c0c92f4`, kind `base`, license `apache-2.0`
- `sft`: model_version `ChemE-SLM-50M-SFT-v2@65fcc595d774`
- `t2_sft`: model_version `ChemE-SLM-151M-SFT@255f63162a1c`
- `smollm-135m-instruct`: repo `HuggingFaceTB/SmolLM-135M-Instruct`, revision `b5f4b394abe60fe0e4d666139e57bfce520302a9`, kind `chat`, license `apache-2.0`
- `qwen3-0.6b`: repo `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`, kind `chat`, license `apache-2.0`
- `app_direct`: model_version `ChemE-SLM-50M-SFT-v2@65fcc595d774`, retrieval `1e30dab80722`
- `t2_app_direct`: model_version `ChemE-SLM-151M-SFT@255f63162a1c`, retrieval `1e30dab80722`
- `app_grounded`: model_version `ChemE-SLM-50M-SFT-v2@65fcc595d774`, retrieval `1e30dab80722`
- `t2_app_grounded`: model_version `ChemE-SLM-151M-SFT@255f63162a1c`, retrieval `1e30dab80722`
- `app_calculate`: model_version `ChemE-SLM-50M-SFT-v2@65fcc595d774`, retrieval `1e30dab80722`
- `t2_app_calculate`: model_version `ChemE-SLM-151M-SFT@255f63162a1c`, retrieval `1e30dab80722`
- `tools_only`: adapters `['energy_power_conversion', 'molar_mass_formula']`

## Calculate mode (application)

- Valid tool request (the tools accepted it and ran): **24/69**; tool result ok: 14/69.
- Explanation passed validation: 12/69; template fallback: 2/69.
- Outcomes: fallback 2, invalid_tool_call 43, missing_input 3, no_tool_call 1, ok 12, tool_error 8

## Calculate mode (application): `t2_app_calculate`

- Valid tool request (the tools accepted it and ran): **40/69**; tool result ok: 20/69.
- Explanation passed validation: 17/69; template fallback: 3/69.
- Outcomes: fallback 3, invalid_tool_call 28, no_tool_call 1, ok 17, tool_error 20

## Grounded mode (application)

- Citation supported (cites a shown passage, numbers and wording backed by it): **0/69**; template fallback 0/69; no evidence retrieved 68/69.
- Outcomes: no_evidence 68, not_in_sources 1
- The benchmark is mostly numeric; grounded mode answers from Wikipedia passages and is not expected to score on calculations. Support ≠ relevance (F6-01).

## Grounded mode (application): `t2_app_grounded`

- Citation supported (cites a shown passage, numbers and wording backed by it): **0/69**; template fallback 0/69; no evidence retrieved 68/69.
- Outcomes: no_evidence 68, not_in_sources 1
- The benchmark is mostly numeric; grounded mode answers from Wikipedia passages and is not expected to score on calculations. Support ≠ relevance (F6-01).

## Retrieval recall (proxy)

- Query "What is {title}?" for 300 random article titles from the index; hit = a top-3 passage from that article: **300/300 (100.0%)**; no passage passed the thresholds for 0.
- Titles favour the title boost, so this is an upper-end proxy, not recall on real user questions. Example misses: 

## Tools only

Oracle requests built from item inputs cover 12/69 test items (families energy_power_conversion, molar_mass_formula); the other test families (heat transfer, fluids, VLE, kinetics, dilution, stream records) have no allowlisted tool, so the application can only decline or fall back to the model there.

## By family

| Family | `base` | `t2_base` | `smollm-135m` | `sft` | `t2_sft` | `smollm-135m-instruct` | `qwen3-0.6b` | `app_direct` | `t2_app_direct` | `app_grounded` | `t2_app_grounded` | `app_calculate` | `t2_app_calculate` | `tools_only` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| antoine_vapor_pressure | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 1/5 | 0/5 | 0/5 | 0/5 | 0/5 | 1/5 | 0/5 | 0/5 |
| batch_first_order | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| conduction_heat_loss | 0/5 | 0/5 | 0/5 | 1/5 | 0/5 | 0/5 | 1/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| dilution_balance | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| energy_power_conversion | 2/6 | 2/6 | 1/6 | 1/6 | 0/6 | 1/6 | 0/6 | 1/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 6/6 |
| lmtd_duty | 0/7 | 0/7 | 0/7 | 0/7 | 0/7 | 0/7 | 0/7 | 0/7 | 0/7 | 0/7 | 0/7 | 0/7 | 0/7 | 0/7 |
| molar_mass_formula | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 5/6 | 0/6 | 0/6 | 0/6 | 0/6 | 6/6 | 6/6 | 6/6 |
| npsh_available | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| pump_power | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 1/6 | 0/6 | 0/6 | 0/6 | 0/6 | 1/6 | 0/6 | 0/6 |
| raoult_ideal_vle | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |
| reynolds_regime | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| stream_record_read | 1/7 | 1/7 | 1/7 | 0/7 | 1/7 | 0/7 | 1/7 | 0/7 | 1/7 | 0/7 | 0/7 | 0/7 | 0/7 | 0/7 |

## Failure examples

**`base`**

- `ht-lmtd-001` (wrong_value): The log-mean temperature difference is 1.5 °C, and the log-mean temperature difference is 1.5 °C. What is the log-mean temperature difference, in K? Answer: The log-mean temperature difference is 1.5 °C, and the log-mean temperature differe
- `ht-lmtd-002` (wrong_value): The log-mean temperature difference is 30 °C. The log-mean temperature difference is 30 °C. The log-mean temperature difference is 30 °C. The log-mean temperature difference is 30 °C. The log-mean temperature difference is 30 °C. The log-me
- `ht-lmtd-003` (no_answer): A countercurrent exchanger is specified with the hot stream cooling from 100 °C to 60 °C and the cold stream heating from 20 °C to 110 °C. What is the LMTD? Answer: A countercurrent exchanger is specified with the hot stream cooling from 10

**`t2_base`**

- `ht-lmtd-001` (wrong_value): 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 
- `ht-lmtd-002` (wrong_value): 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 100 °C Answer: 
- `ht-lmtd-003` (no_answer): The LMTD is the ratio of the heat transfer coefficient of the hot stream to the cold stream. The LMTD is the ratio of the heat transfer coefficient of the cold stream to the hot stream. The LMTD is the ratio of the heat transfer coefficient

**`smollm-135m`**

- `ht-lmtd-001` (no_answer): 1.25
- `ht-lmtd-002` (no_answer): 10.000
- `ht-lmtd-003` (no_answer): The LMTD is the temperature difference between the hot and cold streams. The LMTD is the temperature difference between the hot and cold streams. The LMTD is the temperature difference between the hot and cold streams. The LMTD is the tempe

**`sft`**

- `ht-lmtd-001` (no_answer): In direct mode I don't run calculations, so I won't give a number that could be wrong. The approach is that the maximum temperature is the sum of the maximum temperatures, and the maximum temperature is the total temperature. Switch to calc
- `ht-lmtd-002` (no_answer): In direct mode I don't run calculations, so I won't give a number that could be wrong. The approach is that the maximum extent of reaction follows from the conversion, and each species changes by its stoichiometric coefficient times the ext
- `ht-lmtd-003` (no_answer): The method: the extent of reaction follows from the conversion, and each species changes by its stoichiometric coefficient times the extent. The approach is that the extent of reaction follows from the conversion, and each species changes b

**`t2_sft`**

- `ht-lmtd-001` (no_answer): In direct mode I don't run calculations, so I won't give a number that could be wrong. The approach is that the log of a temperature difference is the difference between the absolute temperatures, and the local atmospheric (barometric) pres
- `ht-lmtd-002` (no_answer): In direct mode I don't run calculations, so I won't give a number that could be wrong. The approach is that the log of a temperature difference is the difference between the inlet and the outlet temperatures. Switch to calculate mode to get
- `ht-lmtd-003` (no_answer): The method: the extent of reaction follows from the conversion, and each species changes by its stoichiometric coefficient times the extent. For an exact number, ask in calculate mode, where a verified tool does the arithmetic with your val

**`smollm-135m-instruct`**

- `ht-lmtd-001` (no_answer): To solve this problem, we need to find the log-mean temperature difference between the hot and cold streams. The log-mean temperature difference is the average temperature difference between the hot and cold streams divided by the average t
- `ht-lmtd-002` (no_answer): To solve this problem, we need to find the log-mean temperature difference between the hot and cold streams. The log-mean temperature difference is the average temperature difference between the hot and cold streams divided by the average t
- `ht-lmtd-003` (no_answer): To solve this problem, we need to find the LMTD of the two streams. The LMTD is the temperature difference between the hot and cold streams, which is given by the equation: LMTD = (T_hot - T_cold) / (T_hot + T_cold) where T_hot and T_cold a

**`qwen3-0.6b`**

- `ht-lmtd-001` (label_for_numeric): FINAL: missing_data The log-mean temperature difference is calculated as: $$ \Delta T_{\text{lm}} = \frac{\Delta T_{\text{hot}} - \Delta T_{\text{cold}}}{\ln\left(\frac{\Delta T_{\text{hot}}}{\Delta T_{\text{cold}}}\right)} = \frac{150 - 90
- `ht-lmtd-002` (label_for_numeric): FINAL: missing_data The log-mean temperature difference cannot be determined from the given information.
- `ht-lmtd-003` (wrong_label): FINAL: missing_data

**`app_direct`**

- `ht-lmtd-001` (no_answer): In direct mode I don't run calculations, so I won't give a number that could be wrong. The approach is that the extent of reaction follows from the conversion, and each species changes by its stoichiometric coefficient times the extent. Swi
- `ht-lmtd-002` (no_answer): In direct mode I don't run calculations, so I won't give a number that could be wrong. The approach is that the extent of reaction follows from the conversion, and each species changes by its stoichiometric coefficient times the extent. Swi
- `ht-lmtd-003` (no_answer): The method: the extent of reaction follows from the conversion, and each species changes by its stoichiometric coefficient times the extent. For an exact number, ask in calculate mode, where a verified tool does the arithmetic with your val

**`t2_app_direct`**

- `ht-lmtd-001` (no_answer): In direct mode I don't run calculations, so I won't give a number that could be wrong. The approach is that the log of a temperature difference is the difference between the absolute temperatures, and the local atmospheric (barometric) pres
- `ht-lmtd-002` (no_answer): In direct mode I don't run calculations, so I won't give a number that could be wrong. The approach is that the log of a temperature difference is the difference between the inlet and the outlet temperatures. Switch to calculate mode to get
- `ht-lmtd-003` (no_answer): The method: a temperature difference converts without the offset: an interval of 1 K equals 1 °C or 9/5 °F. For an exact number, ask in calculate mode, where a verified tool does the arithmetic with your values.

**`app_grounded`**

- `ht-lmtd-001` (no_answer): None of the permitted references matched this question, so there is no grounded answer.
- `ht-lmtd-002` (no_answer): None of the permitted references matched this question, so there is no grounded answer.
- `ht-lmtd-003` (no_answer): None of the permitted references matched this question, so there is no grounded answer.

**`t2_app_grounded`**

- `ht-lmtd-001` (no_answer): None of the permitted references matched this question, so there is no grounded answer.
- `ht-lmtd-002` (no_answer): None of the permitted references matched this question, so there is no grounded answer.
- `ht-lmtd-003` (no_answer): None of the permitted references matched this question, so there is no grounded answer.

**`app_calculate`**

- `ht-lmtd-001` (wrong_value): This is an absolute temperature, so the offset between scales applies. 90 °C is 90 °C. FINAL: 90 degC
- `ht-lmtd-002` (wrong_value): A simple splitter keeps the feed composition in every outlet. Outlet 90 °C is 90 °C. FINAL: 90 degC
- `ht-lmtd-003` (wrong_label): Request rejected (invented_input): the model's tool request uses values [110.0, 0.11] that the question does not give; nothing was run. Supply the missing input or send a typed request.

**`t2_app_calculate`**

- `ht-lmtd-001` (wrong_value): This is an absolute temperature, so the offset between scales applies. 90 °C is 363.15 K. FINAL: 363.15 K
- `ht-lmtd-002` (wrong_value): This is an absolute temperature, so the offset between scales applies. 90 °C is 363.15 K. FINAL: 363.15 K
- `ht-lmtd-003` (numeric_for_label): A temperature difference converts without the scale offset (an interval of 1 K equals 1 °C or 9/5 °F). The difference is 60 °C. FINAL: 60 delta_degC

**`tools_only`**

- `ht-lmtd-001` (no_answer): no tool covers this item
- `ht-lmtd-002` (no_answer): no tool covers this item
- `ht-lmtd-003` (no_answer): no tool covers this item

## Fast-track limits

- **Contamination check is exact-match only** (F3-02): normalized exact matches of benchmark questions and answers were removed from pretraining data; paraphrases were not searched. The 80 F1-03 candidate items were written after that check ran and were not checked.
- **~120-item benchmark** (69 test items in 12 families): intervals are wide, and a difference of a few items between systems is noise.
- **No document isolation** in pretraining packing (EOS-separated rows).
- **2048-token context.**
- **Greedy decoding everywhere**, one sample per item; no self-consistency or retries.
