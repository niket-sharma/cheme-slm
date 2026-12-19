# SFT: t1_sft_v2 (F5-01)

- Base checkpoint `runs/t1/step_00005723.pt` (unchanged); chat format `cheme-chat-v1`; loss on assistant tokens + EOS only
- Data: 3900 train / 203 val conversations; 0 dropped as longer than one row; 301,068 target tokens per epoch in 483 packed rows
- Training: 53 updates, 460,100 target tokens (≈1.5 epochs); peak LR 0.0001
- Seed drafts: 22 agent-drafted conversations, 0 reviewed by a human (**review pending**)

## Train data by category

| category | rows |
|---|---:|
| calculation | 1381 |
| concept | 468 |
| direct_calculation | 271 |
| grounded | 847 |
| method_concept | 285 |
| missing_input | 366 |
| refusal | 238 |
| seed | 44 |

## Losses (nats/token)

| metric | base | SFT |
|---|---:|---:|
| SFT validation CE (assistant tokens) | 2.9944 | 0.4364 |
| Pretraining held-out CE, weighted | 3.0868 | 3.3376 |
| … cheme_reference | 2.1797 | 2.3579 |
| … code | 2.5839 | 3.1049 |
| … math | 3.1804 | 3.6057 |
| … science | 2.7753 | 2.9763 |
| … web | 3.4637 | 3.7012 |

## Dev benchmark (evaluation/cheme/dev.jsonl)

Base: plain `Question/Answer` prompt (it has never seen the chat format). SFT: chat prompt in calculate mode (tool calls executed by the allowlisted tools) and in direct mode (no tools). Dev items share families with some SFT calculation templates, so this is in-distribution for those families; test families are excluded from SFT data.

| model / prompt | correct | tool calls | invalid calls |
|---|---:|---:|---:|
| base / plain | 0 / 28 | n/a | n/a |
| SFT / calculate | 10 / 28 | 20 (15 ran without error) | 7 |
| SFT / direct | 0 / 28 | 0 (not executed: mode violation) | 0 |

### Per item (SFT, calculate mode)

| item | family | correct | grader | tool call |
|---|---|---|---|---|
| units-gauge-001 | pressure_gauge_absolute | yes | ok | gauge_to_absolute |
| units-gauge-002 | pressure_gauge_absolute | no | wrong_value | gauge_to_absolute |
| units-gauge-003 | pressure_gauge_absolute | yes | ok | absolute_to_gauge |
| units-dT-001 | temperature_vs_difference | yes | ok | temperature_difference |
| units-dT-002 | temperature_vs_difference | yes | ok | convert_units |
| units-dT-003 | temperature_vs_difference | yes | ok | convert_temperature_difference |
| units-basis-001 | molar_mass_basis | yes | ok | mole_to_mass_fractions |
| units-basis-002 | molar_mass_basis | no | wrong_value | mass_to_mole_fractions |
| units-basis-003 | molar_mass_basis | no | no_answer | invalid |
| stoich-001 | combustion_stoichiometry | no | unit_mismatch | mixer_balance |
| stoich-002 | combustion_stoichiometry | no | no_answer | invalid |
| stoich-003 | limiting_reactant | no | no_answer | invalid |
| stoich-004 | limiting_reactant | yes | ok | limiting_reactant |
| bal-mix-001 | mixer_balance | no | unit_mismatch | mixer_balance |
| bal-mix-002 | mixer_balance | no | unit_mismatch | mixer_balance |
| bal-mix-003 | mixer_balance | no | no_answer | invalid |
| bal-split-001 | splitter_balance | no | no_answer | invalid |
| bal-split-002 | splitter_balance | no | wrong_value | splitter_balance |
| bal-split-003 | splitter_balance | no | numeric_for_label | splitter_balance |
| bal-rxn-001 | reactor_conversion_balance | yes | ok | reactor_conversion |
| bal-rxn-002 | reactor_conversion_balance | yes | ok | reactor_conversion |
| kin-001 | reactor_sizing_first_order | no | unit_mismatch | mixer_balance |
| kin-002 | reactor_sizing_first_order | no | unit_mismatch | mixer_balance |
| kin-003 | reactor_sizing_first_order | yes | ok | — |
| kin-004 | arrhenius | no | no_answer | reactor_conversion |
| thermo-001 | sensible_heat_duty | no | no_answer | invalid |
| thermo-002 | sensible_heat_duty | no | no_answer | invalid |
| thermo-003 | ideal_gas_density | no | missing_unit | mole_to_mass_fractions |

### Sample answers (SFT, calculate mode)

- **units-gauge-001** → Absolute pressure is the local atmospheric pressure (101.325 kPa) plus the gauge reading. The absolute pressure is 351.325 kPa. ⏎ FINAL: 351.325 kPa
- **units-gauge-002** → Absolute pressure is the local atmospheric pressure (101.325 kPa) plus the gauge reading. The absolute pressure is 131.325 kPa. ⏎ FINAL: 131.325 kPa
- **units-gauge-003** → Gauge pressure is the absolute pressure minus the local atmospheric pressure (0.98 bar), so the gauge reads 1.52 bar. ⏎ FINAL: 1.52 bar
- **units-dT-001** → A temperature difference converts without the scale offset (an interval of 1 K equals 1 °C or 9/5 °F). The difference is 65 °C. ⏎ FINAL: 65 kelvin
- **units-dT-002** → A temperature difference converts without the scale offset (an interval of 1 K equals 1 °C or 9/5 °F). The difference is 300 K. ⏎ FINAL: 300 K
- **units-dT-003** → A temperature difference converts without the scale offset (an interval of 1 K equals 1 °C or 9/5 °F). The difference is 18 °F. ⏎ FINAL: 18 delta_degF
