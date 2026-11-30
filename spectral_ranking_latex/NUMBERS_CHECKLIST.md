# In-text numbers: paper vs submitted data vs corrected baseline

**Restructured 2026-11-30 to four-document structure.** Main paper (27 pages) + 3 supplements (S1 method-only, S2 specification sensitivity, S3 errors). New sections in §4 Sensitivity & Uncertainty and restructured §5 Results. Numbers below updated for the restructure; prior 2026-11-27 notes remain for reference. 

**Main paper structure (2026-11-30):**
- §1: Introduction (problem statement, main findings)
- §2: Model in Brief (2×2 block matrix display)
- §3: Corpus selection, data quality, field classification (finance/accounting rule)
- §4: Sensitivity & Uncertainty (NEW section)
  - Band rule summary: moved from §3 Data quality
  - Bootstrap summary: 1,000 replicates resample citing works; median half-width 0.12 dex (journals) / 0.07 dex (institutions); fractional rank ±0.6% top 100, ±6% median, ±13% p90
  - Monte Carlo summary: 4 error types (source, institution, reference, year_swap) at measured rates; top 10% essentially unchanged; corrected units move to 0.39 dex, other units s.d. 0.006–0.036
  - Specification summary table: τ, ρ, t_c, ω, ε, χ, α, μ, σ with effect sizes; moves 0.1–0.3 dex s.d.
- §5: Results (restructured institutions-first)
  - §5.1 Fields: E/B, finance/accounting, split-node checks
  - §5.2 Survivorship: Table 4, exits counted
  - §5.3 Tiers and validation: Table 5 (journals), Table 7 (institutions), Table 6 (AIS/MNCS), 3 new figures
  - §5.4 Enclaves
- §6: Discussion (Section 6.1 limitations and conditions of use)
- §7: Prospects

**Supplements:**
- S1 Framework: method-only, full math, Katz–Hubbell, cost table (bipartite 2.6 s, replicates 2.4–3.3 s)
- S2 Specification Sensitivity: 7 parameters + 5 error types, full results
- S3 Errors & Uncertainties: bootstrap, Monte Carlo, identity anomalies

**Figures (16 total):**
- Main (8): fig_2 (field distribution), fig_3 (rank curves + scatters), fig_4 (λ₂ separation), fig_5 (parameter sensitivity), fig_6 (time stability), fig_inst_tiers (box plots), fig_inst_tiers_split (split sharpening), fig_indicators (4-panel AIS/MNCS)
- S2 (6): sensitivity plots
- S3 (2): bootstrap and MC results

**Key numbers for §4 Sensitivity & Uncertainty:**
- Band rule: moved from §3; describes τ_U, τ_S thresholds
- Bootstrap (resample, ω=0): median half-width 0.12 / 0.07 dex; rank error ±0.6% (top 100), ±6% (median), ±13% (p90)
- Monte Carlo (source, institution, reference, year_swap): p95 ≤ 2% top 10%; median absolute error s.d. by unit type 0.006–0.036 dex
- Specification table: 9 parameter choices + cross-checks; effect sizes 0.1–0.3 dex s.d.
- Self-reference flag σ: 3 test runs show σ=1 (drop self-cites) does not qualitatively change top rankings but reduces densely self-citing clusters

**Key numbers for §5.3 Validation and new figures:**
- Table 5 (Journal tiers): AJG, ABDC, AIS, SJR, RePEc quartiles; misplaced = beyond adjacent tier
- Table 6 (Indicators): v vs AIS (n=1,018, r=0.88, slope=1.05, offset=−0.02); v vs MNCS (n=3,543, r=0.76 journals, r=0.51 institutions); Δv vs citer standing (r=0.70–0.76)
- Table 7 (Institution tiers): GRAS Economics, Finance, Management, Business Administration + RePEc; π ordered on all; v on top 3
- Fig. 8a–d (fig_indicators): scatter v vs AIS (n=1,018), scatter v vs MNCS (n=3,543), scatter Δv vs citer standing, histogram Δv
- Fig. 7 (fig_inst_tiers): box plots of π and v by tier (5 lists)
- Fig. 7b (fig_inst_tiers_split): split nodes; E node sharpens π tier separation for GRAS Econ (0.7–1.6 → 2.5–4.2 band widths)

---

**Earlier notes (2026-11-27 and prior):**

**Restructured 2026-11-27.** The paper is now `main.tex` plus `supplement1.tex` (framework, flow structure, notation) and `supplement2.tex` (error studies, identity anomalies). Line numbers below refer to the pre-split files. New numbers added in the restructure:
- §3 Data quality and S2.3: 99 accepted institution corrections (35 merges incl. 22 namesake, 6 drops, 58 includes; 2 rejected) + 2 journal merges; institutions 1,957 → 1,979, journals 1,565 → 1,564; removed identifiers 0.86% of institution a_p in the locked baseline; spillover s.d. 0.006 (institutions, p99 0.014) / 0.036 (journals, p99 0.10), 36 journals > 0.06 dex; moved-units table (Brown 2.46 → 6.06, rank 106 → 10, …). Source: scratch `s2_anomalies.py` (locked vs `econ_bus_rev` baseline rankings).
- §4.4 error summary: resample median half-width 0.12 / 0.07 dex; rank half-width ±0.6% (top 100), median ±6% and p90 ±13% below; metadata errors p95 ≤ 2% for the top 10%.
- §4.5 comparison: `data/benchmark_journals_ais.csv`, `data/mncs_comparison_summary.csv`, `_by_rank.csv`, `data/mncs_comparison_full_summary.csv` (`tab:indicator_agreement`).
- Abstract trimmed to 197 words (QSS limit 200).

**Completed 2026-11-27** (plan items after the restructure):
- §4.1 finance check: `data/finance_reclassification.csv` (registry vs rule): clique 9/10 same, share 26.1% vs 25.5%, E–B displacement ×2.2 vs ×1.7 journal-only, ×1.08 vs ×1.04 bipartite.
- §4.1 split-node check: `split_institution_ranking.py` re-run 2026-11-27 (after the finance rule), log in scratch: journals E/B median shift −0.006/−0.014, scatter 0.045/0.034; institutions recombined scatter 0.012; clique share of journal π (bipartite EBAX) 7.9% → 8.7%; non-clique top 20 4E/16B → 6E/14B; EB-corpus E–B displacement 0.017 dex whole, 0.000 split.
- §4.2 survivorship: `data/survivorship_transitions.csv` (`tab:survivorship`): v>1 in 2000–04 retained 97/116 journals (84%), 106/112 institutions (95%); exits 4 and 1; consecutive retention 89→80% (journals), 91→87% (institutions); v<1 risers 25% / 64%; of 2020–24 institutions, 93% of v<1 and 42% of v>1 not ranked in 2000–04.
- §4.5 tiers: `data/benchmark_journals_summary.csv` (bipartite, all fields) → `tab:journal_tiers`; misplaced = sig_above + sig_below; FT50 v* 2.13 (3 below, 45 above), UTD24 v* 2.25 (1 below, 57 above).
- §4.5 institutions: `data/benchmark_institutions_summary.csv` (re-run 2026-11-27, bands from the re-run bootstrap) → `tab:institution_tiers`.
- §5 limitations: Fed Minneapolis a_p = 44.4 (2020–24, author-fractional); NBER #2, CEPR #4 among institutions.
- S1 cost table: `data/computational_cost.csv` (bipartite 2.6 s, counts 0.7 s, MNCS 1.2 s, …); replicate times 2.4–3.3 s from `econ_bus_rev/logs/error_studies_20261126_1120/STATUS` and the year_swap log.
- Main text 8,413 words by texcount including abstract, table cells and addenda (prose about 7,600); the Katz–Hubbell/self-reference paragraph and Fig. 5d moved to S1 (`sec:kh`) to keep within the QSS 8,000-word guide.

Regenerated 2026-11-24.

- **Corrected baseline:** `econ_bus_rev` (identity corrections, restored type-excluded institutions, journal merges), run with `ECONBUS_CONFIG=config.rev.yaml`.
- **"Submitted data":** the same scripts run on the locked `econ_bus` folder. Figures and tables from that run are in `plots/qss_submitted/` and `tables/qss_submitted/`; the locked data was not written.
- **Bootstrap and metadata-error figures** (`fig_boot_envelope_resample`, `fig_boot_ratio_facet`): **regenerated 2026-11-26** from the error studies re-run on the corrected baseline with ω = 0 replicates (`run_error_studies.sh`). Submitted versions are kept in `plots/qss_submitted/`. Benchmark summaries (`data/benchmark_*_summary.csv`) use the new resample bands; the per-field rows of `benchmark_journals_summary.csv` were regenerated under the finance/accounting rule on 2026-11-26 (all-field rows unchanged). `data/benchmark_journals_ais.csv` (cardinal AIS comparison): bipartite v vs AIS corr 0.88, RMA slope 1.05, median log v − log AIS −0.017 dex, 390 in / 412 near / 216 far of 1,018; MNCS vs AIS corr 0.77.

**Applied 2026-11-24** to `04_results.tex` and `05_discussion.tex`: every *update* and *stale* item, plus "OAJ" → "OAS" and "anticipted" → "anticipated". The link-density table was applied later the same day using the `paper_numbers.py` definition. The submitted values could not be reproduced:
- the stated definition gives a mean error of 0.23 dex or more;
- defining Rest as *v* < 1 journals does not reproduce them either;
- neither does the older τ<sub>I</sub>/τ<sub>S</sub> = 10/5 corpus, rebuilt for the test;
- neither do binary links, ρ = 1, or other choices of top-ten.

The new ratios are 74× and 70×, and Top-B → Top-E is 5.1×. Not applied: the survivorship addition. Ritzberger now reads one journal not in the corpus (Games and Economic Behavior, absent from the corpus), J. Mathematical Economics with *v* < 1, and one ambiguous rather than four.

**Status codes**

| Code | Meaning |
|---|---|
| update | Number changes with the corrected baseline. |
| stale | The paper value already disagreed with the submitted data. |
| ok | Unchanged. |
| check | Needs a decision. |

**Sources** (script → output):
- `fig_3.py` → log;
- `table_kernel_structure.py` → `tables/table_kernel_structure.tex`;
- `fig_stability.py` → log;
- `fig_5.py` → `plots/fig_5_stability.csv`;
- `analyse_enclaves.py` → `tables/table_enclaves.tex` plus log;
- `paper_numbers.py` (clique, link density, top-20, ABDC, Ritzberger);
- `fig_6.py` → log.

## §4 Results: opening and Fig. 1 (`04_results.tex` l.10)

| Quantity | Paper | Submitted data | Corrected | Status |
|---|---|---|---|---|
| Fraction of sources with *v* ≥ 1 (rank position of *v* = 1) | ≈15% | 19.2% | 19.4% | stale → "≈19%" |
| Fraction of institutions with *v* ≥ 1 | ≈25% | 27.4% | 26.5% | stale → "≈27%" |

## Kernel structure table (l.53–60) and text (l.65)

| Quantity | Paper | Submitted | Corrected | Status |
|---|---|---|---|---|
| C<sub>II</sub> fan-out *K̄* | 256 | 256 | 255 | update |
| C<sub>IS</sub> *J*<sub>col</sub> / *K̄* | 0.84 / 97 | 0.84 / 97 | 0.83 / 95 | update |
| M<sub>I</sub> *J̄* / *K̄* | 0.91 / 960 | 0.91 / 960 | 0.90 / 951 | update |
| Fan-out ratio C<sub>II</sub>/C<sub>SS</sub> | 7.9× | 7.9× | 7.88× | ok |
| Text: "*J*<sub>col</sub>: 0.83 c.f. 0.90" for M<sub>S</sub> | 0.83 | table 0.84 | 0.84 | stale → 0.84 |
| Text: M<sub>I</sub> "*J̄* = 0.90" | 0.90 | table 0.91 | 0.90 | ok after update |

All other cells are unchanged.

## §4.1 Business and Economics

**Finance/accounting rule adopted 2026-11-26 (referee 3.1).** A journal classed E or A with at least two of four finance/accounting registry signals becomes B, except four economics journals listed in `data/field_rule_exceptions.csv`. Baseline journals: 525 E / 876 B / 101 A / 62 X (registry: 584 / 781 / 137 / 62). The combined (EBAX) baseline and all EBAX/X/EBA runs are unchanged (≤ 1e-9 dex); only the E, B, A and EB runs move. Values after the rule are in the "Rule" column below and are applied to the text. `data/finance_reclassification.csv` now compares registry vs rule: clique 9/10 unchanged (J. Finance out, AEJ: Economic Policy in), clique share of journal π 26.1% → 25.5%, journal-only E-vs-B shift ×2.21 → ×1.68, bipartite ×1.08 → ×1.04.

| Quantity | Corrected (registry fields) | Rule (applied) |
|---|---|---|
| Clique share of π, E+B journal-only | 26.1% | 25.5% |
| Clique share of π, E-only journal-only | 38.8% | 41.7% |
| Link density Top-E/Top-E, Rest-E/Rest-E, All-B/All-B | 53.32, 0.719, 0.767 | 58.80, 0.752, 0.793 |
| Ratios in text | 74×, 70×, 5.1× | 78×, 74×, 3.2× |
| Top-B/Top-B (new sentence: finance-led top-ten B, 54× Rest-B; 9.6% of π in E+B) | 14.19 | 41.66 |
| Top-20 institutions designated E | 19 | 17 (institution labels: E 305, B 882, A 198, X 594; was 401/786) |
| `fig_3eb` journal-only medians E / B | −0.155 / +0.189 | −0.120 / +0.105 |
| `fig_3ef` bipartite medians E / B | −0.015 / +0.018 | +0.014 / −0.003 |
| Ritzberger A+/A by field | 23 E, 1 A | 21 E, 3 B (JF, RFS, JFE) — §5 text updated |

The tables below record the earlier comparisons (submitted vs corrected, registry fields).

| Quantity | Paper | Submitted | Corrected | Status |
|---|---|---|---|---|
| Clique share of π, E+B journal-only | 25.9% | 25.9% | 26.1% | update |
| Clique share of π, E-only journal-only | 38.5% | 38.5% | 38.8% | update |
| Link-density table (`tab:link_density`) and ratios "182×", "161×", "4.4×" | Top-E/Top-E 49.61, Rest-E/Rest-E 0.272, All-B 0.307 … | `paper_numbers.py` gives Top-E/Top-E 52.44, Rest-E/Rest-E 0.713, All-B 0.765 | 53.32, 0.719, 0.767 | **check** |
| Top-20 institutions (E+B, institution-only) designated E | 19 of 20 | 19 | 19 | ok |

**Link-density table: the submitted values cannot be reproduced with the definition stated in the text** (ρ = 0 citation weights, top ten by field-specific journal-only ranking, per-directed-pair average).
- The ratios differ: in the reproduction Top-E is about 74× Rest-E, not 182×.
- The cell "0.4ten" is corrupted.
- The script that made the table is not in the repository.

**Decide:**
- either adopt the `paper_numbers.py` definition and values, with ratios recomputed;
- or find the original definition (possibly binary links or different groups).

## Figures in §4.1

`fig_3eb` and `fig_3ef` are regenerated.
- Separate-vs-combined medians, journal-only: E −0.155, B +0.189 (submitted +0.191).
- Bipartite (right panel of `fig_3ef`): E −0.012 / B +0.018.

## §4.2 Time dependence (l.127–131, Fig. 5 `fig_stability_scatter`)

| Quantity | Paper | Submitted | Corrected | Status |
|---|---|---|---|---|
| Units present in 2000–04 and 2020–24 | 651 sources, 417 institutions | 651, 417 | 651, 411 | update (caption too) |
| *v* > 1 in 2000–04 retaining it in 2020–24 | 86%, 96% | 85.8%, 95.8% | 86.6%, 95.5% | update → "87%, 95%" |
| Share of units with *v* > 1 in each window | ≈15%, ≈25% | sources 16–19%, institutions ≈27% | same | stale → "about one sixth to one fifth of sources and a quarter of institutions" |

Add the survivorship-free counts (referee 3.2) from `data/survivorship_transitions.csv`.

## §4.3 Parameter sensitivity (l.168–179; `plots/fig_5_stability.csv`)

| Quantity | Paper | Submitted | Corrected | Status |
|---|---|---|---|---|
| τ = 40: corpus size | ≈40% S, 57% I | 42%, 57% (663 / 1,125) | 42%, 57% (664 / 1,134) | caption *N* update |
| τ = 40: Spearman | > 0.97 | 0.995, 0.975 | 0.995, 0.974 | ok |
| τ = 40: "lowering by about 0.1 in log *v* (0.06 institutions)" | 0.1 / 0.06 | **median** −0.039 / −0.076; **s.d.** 0.107 / 0.062 | −0.039 / −0.077; 0.106 / 0.062 | **stale**: the paper's figures are the s.d., not the shift |
| τ = 40: median rank shift | 7.5%, 6.4% | 7.5%, 6.4% | 7.4%, 6.6% | update |
| ρ = 1: mean shift sources | −0.07 | −0.075 | −0.075 | ok |
| ρ = 1: s.d. | 0.2 S, 0.1 I | 0.18, 0.11 | 0.18, 0.12 | ok |
| ρ = 1: median rank change | 5% | 5.4%, 5.2% | 5.3%, 5.3% | ok |
| Census 2024 only: s.d. | 0.2, 0.1 | 0.21, 0.10 | 0.21, 0.10 | ok |
| ω: institution s.d. | 0.04 | 0.044 | 0.045 | ok |
| ω: median rank change | < 1.6% | 1.6% | 1.8% | update → "< 2%" |
| ε = 1: "median shift in log *v* 0.3 S, 0.25 I" | 0.3 / 0.25 | **median** 0.037 / 0.155; **s.d.** 0.30 / 0.24 | 0.039 / 0.159; 0.30 / 0.24 | **stale**: the paper's figures are the s.d. |
| ε = 1: rank shift | ≈10% | 8.7%, 11.9% | 8.7%, 12.2% | ok |
| Self-edges removed (α = 0.85): shift for *v* < 1 | ≈ −0.04 | −0.036 S, −0.045 I (no-self vs with-self, μ = 1/N) | −0.034, −0.045 | ok |
| Fig. 5 caption: "baseline (τ<sub>I</sub> = 10, τ<sub>S</sub> = 5 …)" | 10 / 5 | baseline is 20 / 10 | 20 / 10 | **stale** caption |

## §4.4 Errors and uncertainties

Regenerated 2026-11-26 from the re-run (corrected baseline, ω = 0 replicates, each error type separate). The section moves to Supplement 2 (plan §6).

Half-widths are of the 2.5–97.5% interval of (replicate − baseline) fractional rank; "rest" = units below rank 100. S = sources, I = institutions.

| Quantity | Paper | Submitted | Corrected | Status |
|---|---|---|---|---|
| Units in the error studies | — | 1,565 S, 1,957 I | 1,564 S, 1,979 I | — |
| Resample: top ≈100 "narrow" (median half-width) | narrow | 0.006 S, 0.006 I | 0.006 S, 0.006 I | ok |
| Resample: lower ranks "≈±15%" (median / 90th pct half-width, rest) | ≈ ±15% | 0.063/0.134 S, 0.055/0.106 I | 0.062/0.133 S, 0.058/0.112 I | ok |
| Resample: median band half-width in log *v* | — | 0.123 S, 0.065 I | 0.121 S, 0.067 I | ok |
| Errors: "insubstantial among top ≈10%" (95th pct half-width, top 10%; year / ref / inst / source) | insubstantial | S 0.011/0.003/0.003/0.001, I 0.018/0.008/0.006/0.001 | S 0.014/0.003/0.003/0.001, I 0.020/0.007/0.007/0.001 (year = `year_swap`) | ok |
| "1000 replicates" | 1000 | 1000 | 1000 | ok |

**Text changed 2026-11-26** (`04_results.tex`, metadata-error paragraph), because the method changed:
- "Combining a random Stage 1 replicate … with a random Stage 2 replicate …" → each error type is propagated separately (the combined run was removed).
- "To avoid the need to model author uncertainties, we adopt institutional fractionation …" → replicates use the baseline's author-fractional weights, so a zero-error replicate reproduces the baseline exactly.

**Resolved 2026-11-26 — year-uncertainty text.** The paper said 2% of works from 2018–2021 are dropped (2020–21) or inserted (2018–19). The `year_v2` code draws 2% of a 2015–2024 pool, deletes in-window draws and inserts pre-window draws as 2020 works; but the inserted works never appear in the replicate references (0 of ~418k), so the model is in effect a 2% deletion of window works (≈6,000 of 299,810 per replicate). §4.4 text and the Table 3 row now say exactly that, and that misdating into the window is not modelled.

**Superseded 2026-11-26 — boundary-swap year model (`year_swap`).** 2% of works dated 2019, 2020 or 2024 are moved one year across the adjacent window edge (≈1,830 in, ≈4,260 out per replicate; net −14,200 of 1.53M edges); the edge list is rebuilt from `corpus_references` with the edge-list rules (retained-institution works, cited year ≤ citer year + 1, singleton/SCC-pruned units), and a zero-shift replicate reproduces the baseline edges and R_i exactly. 2025→2024 is not modelled (corpus ends in 2024). Bands are now two-sided: units moving > 0.1 dex up/down: S 154/101, I 82/19 (`year_v2`: S 4/227, I 1/36). Median log-v half-width S 0.034→0.038, I 0.025→0.033; top-10% p95 fractional-rank half-width S 0.011→0.014, I 0.015→0.020. Table 3 row and §4.4 paragraph rewritten; `fig_boot_ratio_facet` year row now plots `stage4_year_swap`. One top-10% institution (Morgan State, rank 96) has a 0.25 rank band: one 2020 work carries 234 of its 759 references and is shifted out in 30 of 1,000 replicates (19 under `year_v2`), just past the 2.5% tail.

## §4.5 Enclaves (l.263, `tab:enclaves`)

| Quantity | Paper | Submitted | Corrected | Status |
|---|---|---|---|---|
| HCW 2014–2023 | 8,675 | 9,151 | 9,151 | **stale** |
| HCW with ranked institution and source | — | 8,539 | 8,558 | (new) |

Enclave table, *n*<sub>HCW</sub> / works / median *v* by cluster:

| Cluster | Submitted | Corrected |
|---|---|---|
| Sustainability | 666 / 39,654 | 755 / 45,911 |
| SLR | 332 / 17,478 | 311 / 16,658 |
| Digital & China | 304 / 13,140 | 302 / 13,615 |
| COVID | 265 / 14,807 | 219 / 9,687 |
| Resource curse | 160 / 8,744 | 163 / 8,751 |
| Bitcoin | 70 / 4,492 | 63 / 4,138 |

- Update (`tables/table_enclaves.tex` is regenerated; the paper has the table inline).
- Six clusters, with resource curse in two connected components: ok.

## §5 Discussion (`05_discussion.tex` l.7–9)

| Quantity | Paper | Submitted | Corrected | Status |
|---|---|---|---|---|
| ABDC 2025 A\* journals | 219 | 219 | 219 | ok |
| … in corpus | 128 | 135 | 135 | stale |
| … among the top-*N* by *v* | 92 of 128 | 95 of 135 | 98 of 135 | update |
| … with *v* < 1 | 9 | 5 | 5 | stale |
| Ritzberger A+/A journals | 25 | 25 | 25 | ok |
| … not in corpus | 2 | 1 (Games & Econ. Behavior unmatched by name; check) | 1 | check |
| … with *v* > 1 | 22 | 23 | 23 | stale |
| … with *v* < 1 | 1 (math. econometrics) | J. Mathematical Economics | same | ok in substance |
| "OAJ corpus" (referee 2) | OAJ | → "OAS" | | fix |
| Franceschet paragraph: "≈0.2 (s.d. in log), ≈5%" | | ρ / census s.d. 0.18–0.21; rank 5% | same | ok |

## Figures regenerated in `plots/`

**2026-11-27:** all ten paper figures regenerated on the corrected baseline with "Journals" for "Sources" in panel titles, "Journal misattribution" in the error facet, and the layout superscripts SS, II, bip, joint (fig_3by, fig_3ef). Data unchanged (fig_5_stability.csv differed only at 1e-14 and was restored).

`*.pdf` is gitignored. The submitted versions are reproduced in `plots/qss_submitted/`.

- `fig_3by_latex.pdf` (Fig. 1)
- `fig_3eb_latex.pdf` (Fig. 2)
- `fig_3ef_latex.pdf` (Fig. 3)
- `fig_6_latex.pdf` (Fig. 4)
- `fig_stability_scatter_latex.pdf` (Fig. 5)
- `fig_5_latex.pdf` and `fig_5d_latex.pdf` (sensitivity)
- `enclave_referer_v.pdf`
- also `fig_3a/3bz/3c`, `fig_5a–f`
