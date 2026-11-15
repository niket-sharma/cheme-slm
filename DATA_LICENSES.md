# Data licenses

Every source used for pretraining is listed in `configs/sources.yaml` with a pinned revision and a
license from the allowlist there. **Unknown permission means excluded.** This file is the human
record of the review; the config is the machine-checked one (`cheme_slm.data.sources --validate`).

Review status: **drafted by the coding agent on 2026-11-15 from the dataset cards and repository
LICENSE files; awaiting Niket's sign-off.** Nothing here is legal advice.

| Source | Bucket | License | Attribution / notes |
|---|---|---|---|
| FineWeb-Edu `sample/10BT` (3 of 14 files) | web | ODC-By 1.0 | Penedo et al. (HuggingFaceFW), derived from CommonCrawl; CommonCrawl ToU apply |
| peS2o v2 (full-text files 10–13 of 20) | science | ODC-By 1.0 | Soldaini & Lo (AI2), derived from S2ORC; keyword-filtered toward physical sciences |
| Wikipedia `20231101.en` | cheme_reference | CC-BY-SA 3.0 / GFDL | Wikimedia; keyword-filtered to chemistry and engineering articles |
| BIGPATENT, CPC section C | cheme_reference | CC-BY-4.0 | Sharma, Li & Wang (2019); underlying USPTO text is US public domain |
| OpenWebMath (2 of 114 files) | math | ODC-By 1.0 | Paster et al.; CommonCrawl ToU apply |
| RDKit `Release_2026_09_2` | code | BSD-3-Clause | rdkit.org |
| Cantera `v3.2.0` | code | BSD-3-Clause | cantera.org |
| CoolProp `v8.0.0` | code | MIT | coolprop.org |
| thermo, chemicals, fluids, ht | code | MIT | Caleb Bell |
| Pyomo `6.10.1` | code | BSD-3-Clause | Sandia / Pyomo developers |
| IDAES-PSE `v1.0.1` | code | BSD-3-Clause | IDAES project (US DOE) |

## Excluded or deferred (and why)

| Candidate | Reason |
|---|---|
| arXiv full text | Per-paper licenses vary; most are the arXiv non-exclusive license, which does not permit redistribution. Not reviewed per paper, so excluded. |
| LibreTexts | Mostly CC-BY-NC-SA; non-commercial is compatible with this project but the per-page license mix needs a review pass. Deferred. |
| PubChem, ORD | Permissive, but bulk formats (RDF / protobuf) need their own extractor. Deferred to the v1.1 backlog. |
| DCLM-baseline | CC-BY-4.0, but FineWeb-Edu already fills the web bucket. |
| DWSIM | GPL-3.0. Not in the allowlist for the fast track; add only after a deliberate decision. |
| Any proprietary or employer data | Never. |

## Share-alike note

Wikipedia text is CC-BY-SA. Redistributing the *text* (for example, the normalized snapshots or
the retrieval index in F6-01) must keep that license and attribution. Model weights are not a
redistribution of the text; this project does not take a position beyond that and does not
publish anything without a separate decision (fast plan F7-01).
