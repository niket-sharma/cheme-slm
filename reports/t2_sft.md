# SFT: t2_sft (F5-01)

- Base checkpoint `runs/t2/step_00013352.pt` (unchanged); chat format `cheme-chat-v1`; loss on assistant tokens + EOS only
- Data: 3900 train / 203 val conversations; 0 dropped as longer than one row; 301,068 target tokens per epoch in 483 packed rows
- Training: 54 updates, 458,878 target tokens (≈1.5 epochs); peak LR 0.0001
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
| SFT validation CE (assistant tokens) | 2.8648 | 0.3555 |
| Pretraining held-out CE, weighted | 2.7449 | 2.8833 |
| … cheme_reference | 1.8873 | 1.9840 |
| … code | 2.2397 | 2.6988 |
| … math | 2.8151 | 3.1080 |
| … science | 2.4335 | 2.5362 |
| … web | 3.0557 | 3.1844 |

## Dev benchmark (evaluation/cheme/dev.jsonl)

Base: plain `Question/Answer` prompt (it has never seen the chat format). SFT: chat prompt in calculate mode (tool calls executed by the allowlisted tools) and in direct mode (no tools). Dev items share families with some SFT calculation templates, so this is in-distribution for those families; test families are excluded from SFT data.

| model / prompt | correct | tool calls | invalid calls |
|---|---:|---:|---:|
| base / plain | 1 / 52 | n/a | n/a |
| SFT / calculate | 13 / 52 | 48 (22 ran without error) | 2 |
| SFT / direct | 0 / 52 | 1 (not executed: mode violation) | 0 |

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
| units-basis-003 | molar_mass_basis | no | label_for_numeric | liquefied natural gas |
| stoich-001 | combustion_stoichiometry | no | no_answer | invalid |
| stoich-002 | combustion_stoichiometry | no | missing_unit | mass_to_mole_fractions |
| stoich-003 | limiting_reactant | no | unparseable_final | limiting_reactant |
| stoich-004 | limiting_reactant | no | bad_unit | limiting_reactant |
| bal-mix-001 | mixer_balance | no | label_for_numeric | — |
| bal-mix-002 | mixer_balance | no | label_for_numeric | mixer_balance |
| bal-mix-003 | mixer_balance | no | wrong_value | mixer_balance |
| bal-split-001 | splitter_balance | yes | ok | splitter_balance |
| bal-split-002 | splitter_balance | no | wrong_value | splitter_balance |
| bal-split-003 | splitter_balance | no | numeric_for_label | splitter_balance |
| bal-rxn-001 | reactor_conversion_balance | yes | ok | reactor_conversion |
| bal-rxn-002 | reactor_conversion_balance | no | wrong_value | reactor_conversion |
| kin-001 | reactor_sizing_first_order | no | no_answer | convert_units |
| kin-002 | reactor_sizing_first_order | no | no_answer | convert_units |
| kin-003 | reactor_sizing_first_order | no | numeric_for_label | reactor_conversion |
| kin-004 | arrhenius | no | wrong_value | reactor_conversion |
| thermo-001 | sensible_heat_duty | no | unit_mismatch | temperature_difference |
| thermo-002 | sensible_heat_duty | no | numeric_for_label | splitter_balance |
| thermo-003 | ideal_gas_density | no | unit_mismatch | absolute_to_absolute |
| th-lat-101 | latent_heat_duty | no | label_for_numeric | convert_units |
| th-lat-102 | latent_heat_duty | no | no_answer | convert_units |
| th-lat-103 | latent_heat_duty | no | unit_mismatch | convert_units |
| th-lat-104 | latent_heat_duty | no | numeric_for_label | convert_units |
| kin-rt-101 | residence_time | no | label_for_numeric | convert_units |
| kin-rt-102 | residence_time | yes | ok | reactor_conversion |
| kin-rt-103 | residence_time | no | wrong_value | reactor_conversion |
| kin-rt-104 | residence_time | yes | ok | — |
| th-ig-101 | ideal_gas_molar_flow | no | unit_mismatch | absolute_to_gauge |
| th-ig-102 | ideal_gas_molar_flow | no | no_answer | absolute_to_gauge |
| th-ig-103 | ideal_gas_molar_flow | no | wrong_value | absolute_to_gauge |
| th-ig-104 | ideal_gas_molar_flow | no | unit_mismatch | gauge_to_absolute |
| units-gauge-101 | pressure_gauge_absolute | yes | ok | gauge_to_absolute |
| units-dT-101 | temperature_vs_difference | yes | ok | convert_temperature_difference |
| units-basis-101 | molar_mass_basis | no | unit_mismatch | g/mol |
| stoich-101 | combustion_stoichiometry | no | missing_unit | mass_to_mole_fractions |
| stoich-102 | limiting_reactant | no | wrong_value | limiting_reactant |
| bal-mix-101 | mixer_balance | no | label_for_numeric | mixer_balance |
| bal-split-101 | splitter_balance | no | wrong_value | splitter_balance |
| bal-rxn-101 | reactor_conversion_balance | yes | ok | reactor_conversion |
| kin-101 | arrhenius | no | unit_mismatch | convert_units |
| thermo-101 | sensible_heat_duty | no | unit_mismatch | temperature_difference |
| thermo-102 | ideal_gas_density | no | no_answer | invalid |
| kin-102 | reactor_sizing_first_order | no | no_answer | convert_units |

### Sample answers (SFT, calculate mode)

- **units-gauge-001** → Absolute pressure is the local atmospheric pressure (101.325 kPa) plus the gauge reading. The absolute pressure is 351.325 kPa. ⏎ FINAL: 351.325 kPa
- **units-gauge-002** → Absolute pressure is the local atmospheric pressure (101.325 kPa) plus the vacuum reading. The absolute pressure is 131.325 kPa. ⏎ FINAL: 131.325 kPa
- **units-gauge-003** → Gauge pressure is the absolute pressure minus the local atmospheric pressure (0.98 bar), so the gauge reads 1.52 bar. ⏎ FINAL: 1.52 bar
- **units-dT-001** → A temperature difference converts without the scale offset (an interval of 1 K equals 1 °C or 9/5 °F). The difference is 65 kelvin. ⏎ FINAL: 65 kelvin
- **units-dT-002** → This is an absolute temperature, so the offset between scales applies. 300 K is 80.33 °F. ⏎ FINAL: 80.33 degF
- **units-dT-003** → A temperature difference converts without the scale offset (an interval of 1 K equals 1 °C or 9/5 °F). The difference is 10 kelvin. ⏎ FINAL: 10 kelvin
