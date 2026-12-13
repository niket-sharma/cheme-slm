# Decoded training samples (F3-04)

The F3-04 card requires reading 100 decoded samples from the final shards. This file records
what was read, what was found, and what changed as a result.

## What was read

- **Source:** the final shards in `data/shards` (manifest tokenizer hash `877fa75f…`, 34 shards,
  2.57B train tokens), read through the real `ShardLoader` with the T1 config
  (`configs/t1_50m.yaml`, seed 1234). Rows 0–79 were drawn in phase `ab` and rows 80–99 in
  phase `c`, so the sample follows the training mixture rather than a hand-picked set.
- **Who read them and how much:** read by the coding agent (Claude) on 2026-12-13. For each of the
  100 rows (2,048 tokens each) the agent read the bucket, the number of EOS tokens and the
  **first 220–350 characters** of the decoded text. Whole rows (~8–10k characters each) were
  not read in full.
- **Passes:** two. The first pass, before the row-cursor change below, read 100 rows with full
  excerpts. The second pass, after the change, read 100 rows with 110-character excerpts to
  check document diversity.
- **Not done:** no human has read the samples yet. A human pass over a fresh draw is recommended
  before F4-02 (`uv run python` with the loader as above).

## Findings

| # | Finding | Action |
|---|---|---|
| 1 | **Long documents filled consecutive rows.** With one sequential read position per bucket, a single steroid-epoxidation patent supplied ~15 of the 22 ChemE-reference rows in pass 1, and one geothermal-microbiome paper supplied ~9 science rows. An update would see many correlated rows from one document. | Fixed: the loader now reads each bucket through `data.row_cursors` (64) evenly spaced cursors taken in turn. Pass 2: every row came from a different document. Each token is still a target exactly once per pass, and resume state is unchanged (tests in `tests/test_loader.py`). |
| 2 | EOS boundaries are where expected: documents end with EOS, and the next document starts after it (e.g. `…Speech Therapy Techniques<|endoftext|>It is a not unusual…`). | none |
| 3 | Text decodes cleanly: Unicode (α, β, Δ, µ, °, ×10⁻⁶), LaTeX and code indentation all survive. | none |
| 4 | **Patents (big_patent_c)** flatten sub- and superscripts (`R 1 , R 2`, `CH 3`, `1 H NMR`). They also include long NMR peak lists, claim boilerplate and DNA sequences (`GGAA ACATC…`). | Recorded. Acceptable for T1. A cleaner patent filter is a candidate data improvement. |
| 5 | **open-web-math** includes non-math pages (a rosemary flea-spray recipe, an online-calculator page, raw XYZ molecular coordinates). | Recorded. This is a property of the source; consider a math-density filter later. |
| 6 | The **code** bucket includes numeric data files from the repos (e.g. a Pyomo `.txt` of floats, a CoolProp-style table of `1.648e-03 …`). | Recorded. A candidate filter is to drop non-source extensions in F3-01's include list. |
| 7 | **peS2o** has PDF-extraction artefacts (`PDE6␦`, `p Ͻ 0.001`, `230 • C`). | Recorded; inherent to the source. |
| 8 | Mixture looks right: of the 80 phase-`ab` rows, about half were web; science, ChemE reference and math were present; code appeared at its low 3% weight. | none |

## Exposure under the T1 mixture

`uv run python -m cheme_slm.data.mixture --config configs/t1_50m.yaml`:

| bucket | unique train tokens | ab | c | passes over 1.5B |
|---|---:|---:|---:|---:|
| web | 1508.6M | 0.50 | 0.30 | 0.47 |
| science | 636.2M | 0.24 | 0.33 | 0.60 |
| cheme_reference | 167.8M | 0.12 | 0.25 | 1.25 |
| code | 30.8M | 0.03 | 0.05 | 1.61 |
| math | 229.4M | 0.11 | 0.07 | 0.68 |
