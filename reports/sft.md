# SFT: t1_sft (F5-01)

- Base checkpoint `runs/t1/step_00005723.pt` (unchanged); chat format `cheme-chat-v1`; loss on assistant tokens + EOS only
- Data: 3702 train / 192 val conversations; 0 dropped as longer than one row; 293,210 target tokens per epoch in 476 packed rows
- Training: 51 updates, 446,922 target tokens (≈1.5 epochs); peak LR 0.0001
- Seed drafts: 22 agent-drafted conversations, 0 reviewed by a human (**review pending**)

## Train data by category

| category | rows |
|---|---:|
| calculation | 1425 |
| concept | 475 |
| direct_calculation | 285 |
| grounded | 855 |
| missing_input | 380 |
| refusal | 238 |
| seed | 44 |

## Losses (nats/token)

| metric | base | SFT |
|---|---:|---:|
| SFT validation CE (assistant tokens) | 2.9438 | 0.4120 |
| Pretraining held-out CE, weighted | 3.0868 | 3.3227 |
| … cheme_reference | 2.1797 | 2.3511 |
| … code | 2.5839 | 3.1148 |
| … math | 3.1804 | 3.5986 |
| … science | 2.7753 | 2.9635 |
| … web | 3.4637 | 3.6800 |

## Dev benchmark (evaluation/cheme/dev.jsonl)

Base: plain `Question/Answer` prompt (it has never seen the chat format). SFT: chat prompt in calculate mode (tool calls executed by the allowlisted tools) and in direct mode (no tools). Dev items share families with some SFT calculation templates, so this is in-distribution for those families; test families are excluded from SFT data.

| model / prompt | correct | tool calls | invalid calls |
|---|---:|---:|---:|
| base / plain | 0 / 28 | n/a | n/a |
| SFT / calculate | 7 / 28 | 21 (11 ran without error) | 5 |
| SFT / direct | 0 / 28 | 0 (not executed: mode violation) | 0 |

### Per item (SFT, calculate mode)

| item | family | correct | grader | tool call |
|---|---|---|---|---|
| units-gauge-001 | pressure_gauge_absolute | yes | ok | gauge_to_absolute |
| units-gauge-002 | pressure_gauge_absolute | no | wrong_value | gauge_to_absolute |
| units-gauge-003 | pressure_gauge_absolute | yes | ok | absolute_to_gauge |
| units-dT-001 | temperature_vs_difference | no | wrong_value | temperature_difference |
| units-dT-002 | temperature_vs_difference | yes | ok | convert_units |
| units-dT-003 | temperature_vs_difference | yes | ok | convert_temperature_difference |
| units-basis-001 | molar_mass_basis | yes | ok | mole_to_mass_fractions |
| units-basis-002 | molar_mass_basis | no | wrong_value | mass_to_mole_fractions |
| units-basis-003 | molar_mass_basis | no | no_answer | invalid |
| stoich-001 | combustion_stoichiometry | no | wrong_value | mixer_balance |
| stoich-002 | combustion_stoichiometry | no | no_answer | invalid |
| stoich-003 | limiting_reactant | no | wrong_value | limiting_reactant |
| stoich-004 | limiting_reactant | yes | ok | limiting_reactant |
| bal-mix-001 | mixer_balance | no | label_for_numeric | — |
| bal-mix-002 | mixer_balance | no | no_answer | mixer_balance |
| bal-mix-003 | mixer_balance | no | no_answer | mixer_balance |
| bal-split-001 | splitter_balance | no | wrong_value | splitter_balance |
| bal-split-002 | splitter_balance | no | wrong_value | splitter_balance |
| bal-split-003 | splitter_balance | no | numeric_for_label | splitter_balance |
| bal-rxn-001 | reactor_conversion_balance | no | wrong_value | reactor_conversion |
| bal-rxn-002 | reactor_conversion_balance | no | wrong_value | reactor_conversion |
| kin-001 | reactor_sizing_first_order | no | no_answer | invalid |
| kin-002 | reactor_sizing_first_order | no | no_answer | invalid |
| kin-003 | reactor_sizing_first_order | yes | ok | — |
| kin-004 | arrhenius | no | unit_mismatch | reactor_conversion |
| thermo-001 | sensible_heat_duty | no | unit_mismatch | temperature_difference |
| thermo-002 | sensible_heat_duty | no | numeric_for_label | convert_units |
| thermo-003 | ideal_gas_density | no | no_answer | invalid |

### Sample answers (SFT, calculate mode)

- **units-gauge-001** → Absolute pressure is the local atmospheric pressure (101.325 kPa) plus the gauge reading. The absolute pressure is 351.325 kPa. ⏎ FINAL: 351.325 kPa
- **units-gauge-002** → Absolute pressure is the local atmospheric pressure (101.325 kPa) plus the vacuum reading. The absolute pressure is 131.325 kPa. ⏎ FINAL: 131.325 kPa
- **units-gauge-003** → Gauge pressure is the absolute pressure minus the local atmospheric pressure (0.98 bar), so the gauge reads 1.52 bar. ⏎ FINAL: 1.52 bar
- **units-dT-001** → A temperature difference converts without the scale offset (an interval of 1 K equals 1 °C or 9/5 °F). The difference is 65 °C. ⏎ FINAL: 65 °C
- **units-dT-002** → This is an absolute temperature, so the offset between scales applies. 300 K is 26.85 °C. ⏎ FINAL: 26.85 degC
- **units-dT-003** → A temperature difference converts without the scale offset (an interval of 1 K equals 1 °C or 9/5 °F). The difference is 18 °F. ⏎ FINAL: 18 delta_degF
## Run selection and findings (2026-12-19)

LR and length were chosen on the build before `direct_calculation` was added (3,417 train rows),
by SFT validation CE and pretraining-CE regression only; dev scores were not used to choose.

| run | SFT val CE | pretraining held-out CE (base 3.0868) |
|---|---:|---:|
| 1e-4, 3 epochs | 0.4353 | 3.4351 (+0.35) |
| 5e-5, 1.5 epochs | 0.4811 | 3.2186 (+0.13) |
| **1e-4, 1.5 epochs** | 0.4425 | 3.3110 (+0.22) |

Rule: the smallest regression among runs within 0.01 of the best validation CE → 1e-4 for
~1.5 epochs. Validation CE flattened after ~1.5 epochs in the 3-epoch run.

**Mode discipline.** Before `direct_calculation` existed, the model made a tool call in direct
mode on 14–21 of 28 dev questions (all of which are calculations): nothing in the data showed a
direct-mode answer to a calculation. With 300 such examples (method + "use calculate mode", no
numbers), direct-mode tool calls fell to 0/28. Direct mode now scores 0/28 by design: it states
the method instead of computing.

**What the SFT model gets wrong in calculate mode** (per-item table above): copying a value
into the call with the wrong sign (a 30 kPa vacuum sent as +30) or the wrong unit; picking a tool
for families it has no tool for (combustion, reactor sizing, Arrhenius, heat duty, ideal-gas
density — no allowlisted tool exists for these yet); malformed tool-call JSON on long requests;
and not recognising missing-data or infeasible cases outside its templates. These are expected at
50M parameters; F6's calculate mode validates every request before running it.

**Language-loss regression** of +0.24 nats (weighted) is the cost of SFT without mixing
pretraining data back in; mixing a share of pretraining rows into SFT batches is the standard
remedy if the base-model loss matters for an application path.
