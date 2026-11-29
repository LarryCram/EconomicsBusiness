<!-- Copy of the Claude Code plan file (~/.claude/plans/before-we-start-revising-warm-peacock-*.md), kept in the project. Update both together. -->

# State 2026-11-30 (the LaTeX restructure is still a plan; not executed)

## Decided
- Three supplements: S1 framework (method only), S2 specification sensitivity, S3 errors (current S2).
- Kernel-structure table stays in the main text.
- New self-reference flag σ: 0 keep (default), 1 drop. Defined in S1, row in tab:parameters, effect in S2; matching pipeline flag.
- Institution validation is the main question; journals secondary.
- Tier figures are box plots (IQR box, median line, 1.5×IQR whiskers, all units as faint points, red one-band-width bar). Script committed: `spectral_results_analysis/fig_institution_tiers.py` → `plots/fig_inst_tiers_latex.pdf` (replaces tab:institution_tiers), `fig_inst_tiers_split_latex.pdf`, `fig_journal_tiers_latex.pdf` (journals keep tab:journal_tiers; figure optional).

## Findings so far
- Whole institutions: π tiers ordered in all five lists; v ordered for GRAS Economics, Finance, RePEc, weakly Management, flat for GRAS Business Administration.
- Low-band outliers in GRAS BA/Management are economics- and finance-heavy elites (Chicago, Stanford, Yale, MIT, LSE, Berkeley, Duke): a scope difference, not matching errors.
- E split node vs GRAS Economics / RePEc: top-to-bottom spread rises 7.0→9.7 / 6.1→8.7 band widths (π) and 4.8→6.3 / 3.8→5.1 (v). B node changes nothing for business lists; the elites stay high in their B node because B includes finance/accounting.

## In progress (this session)
1. Split B into finance/accounting (F: field_eb B and ≥2 of the 4 finance/accounting signals, `FIN_ACC_SQL`) and other business (B). Extend `split_institution_ranking.py` with `--fin-split` (tables suffixed `_fin`); rerun; redraw with `fig_institution_tiers.py --split-tag fin`.
2. Top-10 lists: our top 10 (π and v; whole, E node, F node, B node) with bootstrap rank intervals, against the top 10 of each external list, and external-vs-external agreement (GRAS Economics vs RePEc) as the scale of "any ranking" disagreement versus our bootstrap bands.
3. Fix the RePEc SUNY-Binghamton prefix match; review the 64 prefix matches.

## Results 2026-11-30 (finance split and top-10 lists)
- `split_institution_ranking.py --fin-split` (tables `_fin`; 291 B journals with ≥2 finance/accounting signals form F). Conservation exact; journals and recombined institutions unchanged.
- Fin/Acc node vs GRAS Finance: top-to-bottom spread π 4.1→5.0, v 2.7→3.9 band widths (better). Other-business node vs GRAS Management: π 5.9, v 2.6 (no better than whole: 6.4, 2.9); vs GRAS Business Administration: π 3.9, v 1.4 (still flat). Elite schools' other-business nodes keep high v (Chicago 0.51, Stanford 0.65). GRAS Management/BA top 10 are large-output business schools (HK PolyU, Tsinghua, CBS, Monash, Leeds, RMIT, Audencia): those lists measure volume, not influence per work.
- Top 10: GRAS Economics top 10 are all in our top 13 by π (bootstrap rank intervals ±1–2). RePEc top 10 adds World Bank (π rank 99), IMF (70) and Paris School of Economics (256; likely affiliation fragmentation across CNRS/ENS/EHESS in OpenAlex — check). Our top 10 by π includes NBER and CEPR (non-university bodies; GRAS excludes them).
- Disagreement scale, median |Δlog10 rank| over the top 50 of either ranking within common institutions: bootstrap replicate vs baseline 0.02 (95% 0.03); GRAS Economics vs RePEc 0.24; GRAS Management vs GRAS Business Administration 0.64; ours π vs GRAS Economics 0.23; ours E-node π vs GRAS Economics 0.14; ours E-node π vs RePEc 0.32. The within-tier scatter is definitional disagreement between rankings (≈10× our sampling noise), and ours lies inside the envelope of disagreement among established rankings.

## Results 2026-11-30, items 1–5
- Matcher (`benchmark_institutions.py`): an alias is now final (no fall-through to the prefix rule); aliases added for Binghamton, Osaka University (→ The University of Osaka) and Guangdong University of Finance and Economics (→ "Guangdong University Of Finances and Economics"). The prefix rule had matched them to the SUNY system node, Osaka University of Economics and Guangdong University of Finance. 61 prefix matches remain, all checked correct (main campus or department → institution). Tier medians move ≤ 0.01 dex, gaps ≤ 0.12 band widths.
- Paris School of Economics: 82% of PSE authorships (2020–24, authors listing PSE ≥ 2 times) also list another institution (Paris 1, CNRS, Centre d'Économie de la Sorbonne, EHESS, CEPII). Author-fractional counting gives PSE a fraction of each, so a_p = 131 and π rank 256, while v = 2.6 is high. This is joint appointment, not a metadata error; same class as NBER/CEPR (affiliations rather than employers). No correction.
- Non-university bodies (OpenAlex type not education; 140 of 1,979): 2 of our top 10 by π (NBER, CEPR), 3 of the top 50; 4 of the top 10 by v, 16 of the top 50 (central banks with small a_p: Minneapolis Fed a_p 44, Philadelphia Fed 54). GRAS excludes them, so tier comparisons are unaffected. Recommendation (user to decide): keep them in the ranking, mark them (†) in any top-N table, and quote university-only ranks alongside.
- `benchmark_institution_top10.py` → `data/benchmark_institutions_top10_external.csv`, `_top10_ours.csv`, `data/benchmark_ranking_disagreement.csv` (numbers as in the previous section).
- `fig_institution_tiers.py` now defaults to the finance split (`--split-tag fin`).

# LaTeX reorganisation (2026-11-30): commentary, decisions above

User request: S1 must be method-only (no OpenAlex, no corpus facts, because §3 comes after the S1 pointer); parameters main-vs-supp has no logic; move all parameter variations + errors to supplement(s) (S2 params, S3 errors preferred); main order: model → corpus → sensitivity/errors summary → results → discussion; drop tab:cost (mention in text + letter); drop Fig 1 (TikZ schematic); add figures for indicator comparison.

Proposed (see chat reply for detail):
- S1 cleanup: remove tab:cost section; KH/self-ref results + fig_5d → S2; tab:kernel_structure → main results; numerics "in practice" sentences → S2; software: drop OpenAlex snapshot sentence (→ §3/DAS); notation: drop "OpenAlex sources", T1–T5, E/B/A/X; eq:omega "baseline" wording out; add generic self-reference option.
- Rule: main text varies only the substantive arrangements (layout m, field F, window T); S2 holds every specification parameter (τ, ρ, ω, ε, t_c, χ, α/μ, self-refs); S3 = errors (current S2).
- Main: §1 intro, §2 model (no figure; 2×2 block equation; parameter table with "varied in" column), §3 corpus, §4 sensitivity & uncertainty (new short section + summary table; band rule defined here), §5 results (layouts+kernel table, E/B, time, indicators with 2 new figures, enclaves), §6 discussion+limitations, §7 prospects.
- New figures: (A) 4-panel v vs AIS / v vs MNCS journals / v vs MNCS institutions / Δ vs citer standing; (B) tier distributions for journal and institution lists. Data exist in WORKING/benchmarks/*.csv and data/benchmark_institutions_matches.csv.
- Gaps: χ* result promised but never reported; sensitivity summary needs uniform statistics (extend paper_numbers.py).

---

# (Earlier plan) Minimal Zenodo deposit for the QSS revision

## Context
QSS asks authors to "openly share all data essential for reproducing the key findings and conclusions", together with a Data Availability Statement (DAS). It does not ask for raw data, so a deposit of the results layer is enough. The user wants that minimum and nothing more:
- one main table of unit scores across all parameter sets;
- a plan, not yet carried out, for publishing the minimal code that computes v;
- a possible second deposit later holding the frozen OpenAlex-derived corpus.

The deposit reflects the **corrected revision baseline** (`econ_bus_rev`, `ECONBUS_CONFIG=config.rev.yaml`), not the submitted state.

## Data inventory

| Layer | Location | Size | Content | Deposit? |
|---|---|---|---|---|
| Rankings | `econ_bus_rev/rankings.duckdb` | 22 MB | 36 `rk_*` tables, 85,240 rows: unit_idx, unit_type, pi, v, rank_pi, rank_v, a_p | **Yes → main table** |
| Ad-hoc variants | computed inside fig_3ef / fig_5 / paper_numbers | — | SS counterfactual without top-10, bipartite without self-references, diagonal single-mode | **Yes → extra rows** |
| Error studies | `econ_bus/bootstrap_oa_errors/stage4_*` (locked) | 7×(1000×3522) | MC replicates on the pre-correction unit set, ω=1 | **Yes → quantile rows** |
| Unit attributes | `source_master`, `corpus_institutions`, `institution_field_eb` parquets | <1 MB | name, ISSN, ROR, country, field_eb | **Yes → columns** (derived fields only; no WoS or Scopus category strings) |
| Unit-level flow blocks | derived from `el_20242024_EBAX_…_vartau` | 3.2M non-zeros (SS 217k, SI 673k, IS 590k, II 1.75M) | aggregated C blocks for ρ=0, ω=0 | **Yes → optional second file** (recommended) |
| Edge lists | `econ_bus_rev/edge_lists.duckdb` | 3.8 GB | work×institution reference rows | No; rebuildable from the corpus |
| Frozen corpus | `econ_bus_rev/parquet/corpus_*` | ~1.2 GB | works, references, authorships (with author names), institutions | **Deposit 2, deferred** |
| Registry and benchmarks | `data/wos_jcr_eb.csv`, `journals_incites.csv`, ERA/Harzing/WoS/Scopus | small | Clarivate/Elsevier content | **No**: licence. Cover in the DAS instead |
| Raw OpenAlex Feb-2026 | s-drive | TB | — | No. OpenAlex is CC0; cite the snapshot date |

## Deposit 1 (Zenodo, CC-BY 4.0): `econbus_spectral_v_<date>`

### File 1: `econbus_v_scores.csv.gz`
One long ("tidy") table with one row per (run, unit). Estimated ~130k rows and ~5 MB gzipped.

**Run descriptor columns** (flag-value fields; the run label is redundant with them and is there for convenience):
- `run_label`: `baseline`, `F=E`, `t1-fix`, `cf-SS-excl-top10`, `mc-resample`, …
- `data_version`: `revision` or `submitted-units` (error studies only)
- `census_y0, census_y1, target_y0, target_y1`
- `F`: EBAX, EBA, EB, E, B, A or X
- `tau_u, tau_s`
- `unit_set`: vartau or fixtau
- `rho, omega, epsilon`
- `m`: string, e.g. `'0110'`
- `chi`, and `chi_value` (χ* resolved to its number)
- `alpha, mu_type`
- `self_refs` (1/0)
- `excluded_units` (empty, or `top10_SS`)
- `estimate`: `point`, or `mc_<filter>` for the error-study rows

**Unit columns:**
- `unit_type` (S/I)
- `unit_idx`
- `openalex_id` (`S…`/`I…` built from idx)
- `name`
- `issn` (sources)
- `ror`, `country_code` (institutions)
- `field_eb`: sources from `source_master`; institutions from `institution_field_eb`
- `a_p`

**Value columns:**
- `pi`
- `v`
- `rank_v`: within unit type and run
- error-study rows only: `v_q025, v_q16, v_q50, v_q84, v_q975` and the fractional-rank equivalents. These are empty on point rows.
- baseline source rows only: enclave fields from `analyse_enclaves.referer_v_stats` (`hcw`, `referer_v_mean`, `enclave`), so the enclave figure and table can be redrawn.

### File 2 (recommended): `econbus_baseline_flows.csv.gz`
- Columns: `block` (SS/SI/IS/II), `citing_idx`, `cited_idx`, `weight`.
- Contains the ρ=0, ω=0 weights for the baseline corpus over the full vartau unit set. About 3.2M rows, roughly 35 MB gzipped.
- Together with `a_p` and each run's unit set from File 1, this recomputes v exactly for every baseline-corpus variant (m, χ, α, μ, counterfactual exclusion), along with the kernel-structure table and the link-density numbers.
- Variants that change the corpus (F, τ, time windows, ρ, ω, ε) still need Deposit 2 or the code.

### File 3: `README.md`
- data dictionary;
- run legend: which figure or table uses which `run_label`;
- the C_ij convention (row = citing);
- the OpenAlex snapshot date;
- the correction tables applied;
- a note that the error studies use the pre-correction unit set with ω=1;
- licence.

Also deposit the two correction CSVs (`institution_corrections.csv`, `source_corrections.csv`, a few KB each), because they define the corrected unit set.

### Coverage

| Paper item | Reproducible from |
|---|---|
| fig_3by, fig_3eb, fig_6, fig_stability_scatter, fig_5 (all overlays), fig_5d, fig_3ef | File 1 |
| fig_boot_envelope_resample, fig_boot_ratio_facet | File 1 (MC quantile rows) |
| enclave_referer_v and the enclave table | File 1 (enclave columns) |
| table_unit_effects, ABDC/Ritzberger counts, survivorship, benchmarks (tiers) | File 1, plus the public external lists |
| table_kernel_structure, link density d_XY | File 2 |
| Section 3 corpus tables (registry matching, retention) | Not reproducible: needs the registries and the corpus, so it is described in the DAS |

## Implementation (once approved)
1. **New script `spectral_results_analysis/export_zenodo.py`**
   - Pattern it on `export_baseline_rankings.py`, which already joins names, ISSN and country onto rankings.
   - Iterate `util.load_runs()`. Map each row to its `rk_*` table using `run_rankings.table_name()` from `spectral_ranking/run_rankings.py`; do not hand-build table names.
   - Get ad-hoc variants by importing the existing functions rather than copying them: `fig_3ef._run_cf`, and `fig_5._compute_bipartite_v` / `_compute_diag_single_v`.
   - Read the MC quantiles from `econ_bus/bootstrap_oa_errors/stage4_*/{v_s,v_u}_boot.npy` together with `meta.json`. Read only; the path is in the locked folder.
   - Read the enclave columns from `analyse_enclaves.load_v` / `compute_hcw` / `referer_v_stats`.
   - Build File 2 with `build_csr(el, '20242024', 'EBAX', 20, 10, rho=0, m=(1,1,1,1))` and write the COO triplets.
   - Write everything to `WORKING/zenodo/`, never to the repo. Gzip the output and write a `sha256` manifest.
2. **New check script `spectral_results_analysis/check_zenodo.py`**
   - For every point run, compare `v` in the CSV with its `rk_*` table (max abs diff ≤ 1e-12 after the float format).
   - Rebuild a `CSRData` from File 2, restricted to the run's unit set, and pass it to `katz_ranker.rank()` for baseline, SS-only, II-only, full-joint (χ=0.5 and χ*) and both α=0.85 runs. Target: v matches to ≤ 1e-9.
3. Write the README and DAS text (below), then upload to Zenodo by hand. A draft deposit reserves the DOI before the paper is resubmitted.

## Draft Data Availability Statement
> Unit-level influence scores (π, v, ranks) for every parameter set reported, the Monte Carlo error bands, and the aggregated baseline reference-flow matrix are deposited at Zenodo (DOI). The corpus was extracted from the OpenAlex snapshot of February 2026 (CC0). Journal-registry inputs from Web of Science, Scopus, ERA and Harzing, and the Clarivate AIS benchmarks, are subject to their providers' licences and are not redistributed. Code is available from the author on request.

The last sentence changes if the code plan below is carried out.

## Code release plan (plan only; not executed now)
Create a separate small repo, `econbus-spectral`, under an MIT licence, rather than opening this one, which holds referee material, `ZARCHIVE` and machine paths.

**Tier A: compute v from File 2.** About 400 lines.
- `katz_ranker.py`, copied unchanged.
- `csr.py`: the `CSRData` dataclass plus a loader for the flows CSV.
- `recompute_v.py`.
- `requirements.txt` from `qss_lock/requirements-qss.txt`, trimmed to numpy, scipy and pandas.
- CI-free; one pytest that reproduces the baseline v from the Zenodo files.

**Tier B: corpus to v.** About 1,800 lines.
- `apply_institution_corrections.py`, `build_edge_lists.py`, `filter_mode_units.py`, `build_csr.py` and `run_rankings.py`.
- `util/load_config.py`, with an example config.
- `params.csv`.
- This tier needs Deposit 2.

**Excluded:**
- the registry assemblers, which need licensed inputs;
- the OpenAlex extraction (`journal_filter_match_oa`, `load_corpus_entities`), whose snapshot is no longer reproducible;
- bootstrap/MC, figures, benchmarks, analyses, `verify_edge_lists.py` (broken).

**Release:** tag the repo and archive it with the Zenodo–GitHub integration to get a code DOI, then cite that DOI in the DAS.

## Deposit 2 (deferred; only if an editor or referee asks)
`econbus_corpus_feb26`, CC0 to match OpenAlex:
- the frozen corpus parquets from the locked `econ_bus/parquet` (`corpus_works`, `_references`, `_authorships`, `_institutions`, the `*_supp` files and `source_master`), plus the correction CSVs;
- `author_name` dropped, keeping only `author_idx`;
- registry text columns (WoS/Scopus categories) dropped from `source_master`;
- about 1.2 GB.

This is enough to run Tier B and reproduce every `rk_*` table, which `compare_rankings_db.py` checks.

## Verification
- Run `ECONBUS_CONFIG=config.rev.yaml .venv/bin/python spectral_results_analysis/export_zenodo.py`, then `check_zenodo.py`. Both must report every run matched, and the File 2 recompute must agree to within 1e-9.
- Spot-check figures: redraw fig_6 and fig_3by from the CSV alone (a throwaway notebook in the scratchpad), and compare them visually with `plots/`.
- Check that nothing is written to `econ_bus` or `econ_bus_qss_submitted`, and that the locked checksums still verify.
