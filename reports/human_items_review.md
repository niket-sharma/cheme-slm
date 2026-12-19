# Agent review of the human-only items (2026-12-19)

You asked me to review and confirm the items that are waiting on you. I reviewed all of them and
drafted what the plan allows an agent to draft. **I did not sign anything off or mark anything
reviewed**, for three reasons:

- AGENTS.md rule 4: never fabricate reviewed data or permissions.
- The F1-03 card: an agent "must not write the reviewed items".
- The schema requires `reviewer: <name>`, and that name has to be a person who did the review.

A benchmark I wrote and then approved myself would also be graded against an SFT set I wrote.
That is exactly the bias the human review exists to catch.

So this file has two parts: what I checked and found, and a short checklist for your sign-off.

## 1. Benchmark (F1-01 seed + F1-03 growth)

### The 41 seed items: re-checked, no errors found

- **Numeric answers:** I recomputed all 35 from the stated inputs with independent code (plain
  Python, not `chemverify`). All 35 match within their tolerances.
- **Label answers:** I re-derived all 6 by hand:
  - `bal-split-003` is infeasible: a splitter cannot change composition.
  - `kin-003` is missing data: no rate constant.
  - `thermo-002` is missing data: no latent heat.
  - `ht-lmtd-003` is infeasible: a temperature cross in a countercurrent unit.
  - `rec-003` is inconsistent: the fractions sum to 1.1.
  - `rec-004` is missing data: no pressure.

Things a human should still judge:

- `thermo-002` is a latent-heat (vaporization) question filed under family
  `sensible_heat_duty`. Consider moving it to `latent_heat_duty` (new, dev split).
- `bal-mix-003` (benzene in a benzene-free mix, answer 0) is very easy. Keep it or replace it.
- Some seed `references` cite textbook sections (for example "Incropera … §11.3"). I wrote these
  and have not checked them against the books. Verify them or replace them with the governing
  relation, which is what the new items do.

### 80 new candidates: 121 items, 27 families (dev 52 / test 69)

- **Script:** `evaluation/cheme/drafts/f1_03_candidates.py` writes them, with every formula in
  plain view. It recomputes from first principles and doesn't import `chemverify`, so it is an
  independent check on the tools.
- **Marking:** every candidate carries `reviewed: false` and a `notes` line saying it is an
  agent draft.
- **Gold answers:** all 121 grade as correct through the real grader.
- **Spot checks against published data:** for example, the Antoine water item gives 19.87 kPa at
  60 °C; the steam tables give 19.9 kPa.
- **New test families:**

  | Family | Calculation |
  |---|---|
  | `energy_power_conversion` | unit conversions |
  | `molar_mass_formula` | molar mass |
  | `reynolds_regime` | Reynolds number |
  | `pump_power` | shaft power |
  | `conduction_heat_loss` | plane-wall conduction |
  | `antoine_vapor_pressure` | Antoine equation |
  | `batch_first_order` | first-order batch time |
  | `dilution_balance` | dilution balance |

- **New dev families:** `latent_heat_duty`, `residence_time`, `ideal_gas_molar_flow`.
- **Label items:** 17 in total, where declining to give a number is the right answer, against 6
  before.

What I could not do: the contamination check (F3-02) ran before these items existed. They are new
synthetic text, so an exact match in the pretraining pool is unlikely, but it has not been
checked. The SFT data has no items from the new test families; its tool templates do cover unit
conversion and molar mass, which is the point of the tools.

**Status:** `validate --min-items 120 --min-families 15` passes. `--require-reviewed` fails, and
F1-03 stays open until you review.

## 2. SFT content written by me (F5-01 seeds, F5-03 method answers)

- **22 seed conversations** (`artifacts/sft/seed_drafts.jsonl`, shown twice per epoch): all
  technically sound. Two simplifications you may want to tighten:
  - `draft-021` says temperature is "the average kinetic energy of its molecules". Strictly,
    temperature is proportional to the mean translational kinetic energy, and only for an ideal
    gas.
  - `draft-006` "a mass balance is not affected by reaction" holds for *total* mass. Component
    mass balances do have generation and consumption terms; the answer implies this but doesn't
    say it.
- **13 method answers** (`METHOD_QA` in `build_sft.py`: mixer, balance, splitter, extent,
  limiting, pressure, temperature, molar_mass, fractions, steady_state, basis, recycle, yield):
  all correct as written.
- **Generated calculation conversations:** every number was verified by `chemverify` at build
  time (F5-01). They are templates, not facts, so there is nothing further to review there.

## 3. Data licenses (`DATA_LICENSES.md`)

The listed licenses match what I know of each dataset card and repository license. I did not
re-fetch the cards today.

| Source | License |
|---|---|
| FineWeb-Edu | ODC-By |
| peS2o | ODC-By |
| OpenWebMath | ODC-By |
| Wikipedia | CC-BY-SA 3.0 / GFDL |
| BIGPATENT | CC-BY-4.0 |
| RDKit, Cantera, Pyomo, IDAES | BSD-3-Clause |
| CoolProp, thermo, chemicals, fluids, ht | MIT |

Points that need a decision from you, not from me:

- **The retrieval index holds Wikipedia text (CC-BY-SA).** Sharing the index (not the model)
  means keeping CC-BY-SA and attribution. Every chunk carries its license and title.
- **CommonCrawl terms of use** apply to FineWeb-Edu and OpenWebMath.
- **peS2o** is ODC-By at the dataset level. The underlying papers have their own licenses.
  AI2's card treats the dataset as redistributable; you accept that by signing.
- **Publishing the model weights** is a separate decision (F7-01). Nothing has been uploaded.

## 4. Tokenizer (`reports/tokenizer.md`)

- **Round-trip:** 0 failures on 13.4 MB across 8 sets.
- **No merged digits:** no vocabulary entry joins a digit with other characters.
- **Compression:** 0.90× Llama-2's tokens per byte on English and 0.84× on ChemE prose.
- **Weak spot:** edge cases are 1.24× (rare Unicode). That's a known, small weakness.

The model was trained with this tokenizer, so changing it now means retraining from scratch.
Recommendation: sign off.

## Your checklist (about 2–3 hours, mostly the benchmark)

1. **Benchmark.** Read each item in `evaluation/cheme/{dev,test}.jsonl` and check the question,
   inputs, answer, tolerance and family. Fix or delete anything you disagree with. Then set
   `"reviewed": true, "reviewer": "<your name>"` on each item you accept. Then run:

   ```bash
   uv run python -m cheme_slm.evaluation.validate evaluation/cheme \
       --min-items 120 --min-families 15 --require-reviewed
   ```

   If you change test items, rerun the F7-01 comparison afterwards. It is cheap: about 15
   minutes on the GPU.
2. **SFT seeds.** Skim the 22 conversations and the 13 method answers. If you accept them, set
   `reviewed: true` and `reviewer` in `artifacts/sft/seed_drafts.jsonl`.
3. **Licenses.** If you agree with section 3, replace the "awaiting Niket's sign-off" line in
   `DATA_LICENSES.md` with your name and the date.
4. **Tokenizer.** Add a "Signed off by … on …" line to `reports/tokenizer.md`.
