# CLAUDE.md — EconomicsBusiness Project

## Project root
`/home/lc/Projects/EconomicsBusiness` — VS Code workspace, synced to GitHub.

## Folder structure
```
EconomicsBusiness/
  spectral_ranking/        # Python ranking code + tests
  spectral_ranking_latex/  # LaTeX paper (multi-file master)
  spectral_results_analysis/  # Figure scripts (fig_2.py … fig_6.py, fig_boot_envelope.py, …)
  prepare_data/            # OpenAlex data pipeline + tests
  util/                    # Shared helpers: load_config, load_runs, Paths
  data/                    # Small reference files (MB-scale, git-tracked)
  plots/                   # Plots for exploration and publication (git-tracked)
  params.csv               # Run schedule — one row per ranking run
  config.yaml              # Machine-specific data paths (note: actually tracked in git)
  config.rev.yaml          # QSS-revision config → econ_bus_rev (gitignored)
  CLAUDE.md
  PLOTS.md
```

## QSS referee revision (from 2026-11-24)
The paper was submitted to *Quantitative Science Studies* on 2026-06-12 (tag `qss-submitted`). Revision work is on
branch `qss-revision`. See `qss_lock/README.md` for the locked data, OpenAlex snapshot and package versions.
Never point `OPENALEX` at `openalex_jul26`/`openalex_oct26` and never write to `/home/lc/m/working/econ_bus_qss_submitted`.

**Corrected baseline for the revision.** It lives in `/home/lc/m/working/econ_bus_rev`, built from the frozen corpus with no OpenAlex re-extraction.
- To run any script on it, set `ECONBUS_CONFIG=config.rev.yaml` (`util/load_config.py` honours the variable).
- To rebuild it:
  1. Run `prepare_data/apply_institution_corrections.py --source /home/lc/m/working/econ_bus/parquet`. It applies `data/institution_corrections.csv` (merge/drop/include), `data/source_corrections.csv` (journal merges) and the finance/accounting field rule (exceptions in `data/field_rule_exceptions.csv`; `--registry-fields` skips the rule).
  2. Run `build_edge_lists` → `build_institution_field_eb` → `filter_mode_units` → `run_rankings`, all with the same config.
- `--empty` reproduces the locked baseline exactly (checked with `spectral_ranking/compare_rankings_db.py`).
- `verify_edge_lists.py` is broken: it queries the catalog column `t_x`, which no longer exists.
- Revision analyses:
  - `split_institution_ranking.py` (`--fin-split` adds a finance/accounting node F: B journals with ≥2 of the 4 finance/accounting signals; tables suffixed `_fin`)
  - `survivorship_transitions.py`
  - `finance_reclassification.py`
  - `benchmark_journals.py` (tier and membership benchmarks; cardinal log v vs log AIS with v bands → `data/benchmark_journals_ais.csv`)
  - `benchmark_institutions.py`
  - `screen_institutions.py`
  - `paper_numbers.py`
  - `computational_cost.py` (runtime and peak memory of counts, MNCS, journal-only KH, work-level KH, bipartite and joint PF from the baseline edge list, one thread each → `data/computational_cost.csv`; Supplement 1 `tab:cost`)
  - `mncs_comparison.py` (combined v against field-normalised MNCS with paired bootstrap bands → `data/mncs_comparison_summary.csv`, `_by_rank.csv`; `--counting full` gives the FWCI-like full-counting variant → `data/mncs_comparison_full_*.csv`)
  - `fig_institution_tiers.py` (box plots of log π and log v by tier of GRAS Economics/Finance/Management/Business Administration and RePEc → `plots/fig_inst_tiers_latex.pdf`; split E/B (or E/Fin-Acc/B with `--split-tag fin`) nodes against field-matched lists → `fig_inst_tiers_split_latex.pdf`; journals → `fig_journal_tiers_latex.pdf`). Institution validation is the paper's main question; journals are secondary.
  - `benchmark_institution_top10.py` (top 10 of each external institution list and our top 10 with bootstrap rank intervals; disagreement scale median |Δlog10 rank| for external pairs, ours vs each list, and bootstrap replicates → `data/benchmark_institutions_top10_*.csv`, `data/benchmark_ranking_disagreement.csv`)
- In-text numbers are tracked in `spectral_ranking_latex/NUMBERS_CHECKLIST.md`.
- **Restructure completed 2026-11-30.** Four-document structure: main paper (27 pages) plus three supplements. Main: §1 Introduction, §2 Model in Brief (500-word overview + 2×2 block matrix, TikZ schematic deleted), §3 Corpus selection, §4 Sensitivity & Uncertainty (NEW: band rule, bootstrap summary, Monte Carlo error summary, specification summary table), §5 Results (restructured institutions-first with new validation figures), §6 Discussion, §7 Prospects. Supplements: S1 Framework (method-only: full math, numerical methods, flow-structure measures η, Katz–Hubbell sensitivity, computational cost, notation table; 8 pages); S2 Specification Sensitivity (7 parameter choices + 5 error types, full results tables; 6 pages); S3 Errors & Uncertainties (bootstrap, metadata-error Monte Carlo, identity anomalies; 6 pages). Total: 47 pages. Self-reference flag σ (0 keep, 1 drop) implemented and computed for 3 test runs (Supplement 2). All 0 undefined cross-references. 16 figures total: 8 main (fig_2, fig_3, fig_4, fig_5, fig_6, fig_inst_tiers, fig_inst_tiers_split, fig_indicators) + 6 S2 (sensitivity plots) + 2 S3 (bootstrap and MC).
- Submitted-version figures are reproduced in `plots/qss_submitted/`.
- **Error studies are re-run on the corrected baseline (2026-11-26).** `spectral_ranking_bootstrap/run_error_studies.sh` runs `bootstrap_oa_errors.py` (detached; progress in `$WORKING/logs/error_studies_<stamp>/STATUS`):
  - sampling bootstrap = filter `resample`; metadata errors = `source`, `institution`, `reference` and `year_swap` (publication-year errors: 2% of works dated 2019, 2020 or 2024 moved one year across the window edge, edge list rebuilt from corpus references; supersedes `year_v2`, which was in effect a 2% deletion). Error types are never combined (the old combined `all` run was removed).
  - separate economics and business bootstraps: `bootstrap_oa_errors.py --run-label F=E|F=B --stage 1,3` then `--stage 4 --filters resample` → `econ_bus_rev/bootstrap_oa_errors_FE`, `_FB` (resample only).
  - Replicates use the baseline weighting ω=0 (author-fractional) and the pipeline's R_i, so a zero-error replicate reproduces the baseline exactly (≤1e-11 dex). The submitted runs used ω=1 and an R_i count that was off by up to 0.07 dex at zero error.
  - Old scripts (`bootstrap_baseline.py`, `fig_7.py`, combined-run diagnostics) are in `ZARCHIVE/bootstrap_2026_11/`.
- `QSS_REVISION_PLAN.md` and the QSS PDFs are local only (gitignored): they contain referee material.

## Python environment
Always use `.venv/bin/python` and `.venv/bin/pip`. Never invoke bare `python` or `pip`.

## Data
Large parquets live on a separate SSD. Location is machine-specific and set in `config.yaml` (gitignored). Never hardcode paths — always read from config via `util.load_config()` which returns a `Paths` object. Small files (journal lists, corpus sources) live in `data/` and are git-tracked.

## Run schedule: params.csv
`params.csv` (project root, git-tracked) drives the entire pipeline. One row per ranking run. Columns:

```
skip, run_code, tc0, tc1, tt0, tt1, fx, tau_u, tau_s, rho, m, chi, alpha, mu_type, label, ref_units
```

- `skip`: 1 = skip this row, 0 = run
- `run_code`: 8-char string, last-2-digits of tc0/tc1/tt0/tt1 with leading zeros
  e.g. tc0=2000,tc1=2004,tt0=2000,tt1=2004 → `'00040004'`
- `chi=-1`: sentinel for χ* (resolved at runtime); appears as `chiSTAR` in table names
- `label`: human identifier ('baseline', 't1'…'t4', 'F=E', etc.)
- `ref_units`: empty for standard (vartau) runs; `{run_code}_{fx}_tauU{tau_u}_tauS{tau_s}`
  for fixtau runs that inherit the unit set from a reference window
- Time-series runs are identified by `label in {'t1','t2','t3','t4'}`, not by a stage column
- Fixtau runs: label ends in `-fix`; `ref_units` points to baseline window units table

Load via `util.load_runs()` which filters skipped rows and coerces types.

## Table naming conventions
```
Edge lists:    el_{run_code}_{fx}_tauU{tau_u}_tauS{tau_s}_{vartau|fixtau}
Units (raw):   _units_{run_code}_{fx}_tauU{tau_u}_tauS{tau_s}_{vartau|fixtau}
Units (mode):  _units_{run_code}_{fx}_tauU{tau_u}_tauS{tau_s}_{vartau|fixtau}_m{mstr}
Rankings:      rk_{run_code}_{fx}_tauU{tau_u}_tauS{tau_s}_{vartau|fixtau}_rho{rho}_m{m}_chi{chi_str}_alpha{alpha_int}
```
- `_vartau`: unit set derived from τ filter applied to that window's own census
- `_fixtau`: unit set inherited from a reference window (ref_units non-empty in params.csv)
- `chi_str='STAR'` when chi==-1.0, otherwise `str(round(chi*100))` (e.g. 0.5→'50')
- The `_tau_sfx()` helper in each pipeline script computes the suffix from `ref_units`

## Field classification: field_eb
Sources in `source_master.parquet/csv` carry a `field_eb` column (replaces old `field_subset`):

- **'X'**: econ_score + bus_score < 2          (clearly neither — combined signal < 2)
- **'A'**: econ_score == bus_score             (tied — neither dominates; includes e=b=1)
- **'E'**: econ_score > bus_score              (economics-dominant)
- **'B'**: bus_score > econ_score              (business-dominant)

`field_eb` is never NULL. Scores count how many of {era_field, harzing_field, wos_categories, field_name, scopus_asjc} contain econ/business keywords. Scopus contributes 1 to econ_score if ASJC 2000 present, 1 to bus_score if ASJC 1400 present. F=EB corpus filter is `field_eb IN ('E','B','A')`. F=A is the full corpus (no filter). F=X is the neither-signal residual.

**Finance/accounting rule (adopted 2026-11-26, referee 3.1; applied in `apply_institution_corrections.py`, `FIN_ACC_SQL`).** After scoring, a journal classed E or A becomes B if at least two of four signals mark it as finance or accounting: Harzing `F&A`, WoS `BUSINESS, FINANCE`, ERA FoR 3501/3502, OpenAlex top subfield Finance/Accounting. One signal is not enough (ERA 3502 is a secondary code on many economics journals). `data/field_rule_exceptions.csv` keeps J. Monetary Economics, Fiscal Studies, IMF Economic Review and Intereconomics in E. Baseline journals: 525 E / 876 B / 101 A / 62 X. The rule does not affect the EBAX baseline.

## Paper
Multi-file LaTeX in `spectral_ranking_latex/`. Bibliography fed by Zotero (`MyLibrary.bib`, untracked). Committed to GitHub for backup.

**Four-document structure (restructured 2026-11-30)**, sharing `preamble.tex`:

1. **`main.tex`** (27 pages) — the paper:
   - §1: Introduction (problem statement, main findings)
   - §2: Model in Brief (500-word overview + 2×2 block matrix display of four layouts; replaces TikZ schematic)
   - §3: Corpus selection, data quality, field classification (finance/accounting rule applied)
   - §4: Sensitivity & Uncertainty (NEW section, moved before results): band rule summary, bootstrap stability (median half-widths 0.12 journals / 0.07 institutions dex), Monte Carlo error propagation summary, specification summary table unifying sensitivity and error scales
   - §5: Results (restructured institutions-first order): E/B analysis, finance/accounting check, split-node analysis, survivorship (Table 4), journal tiers (Table 5), institutional validation against GRAS and RePEc with per-work and total influence (Table 7), indicator comparison with AIS and MNCS (Table 6, 4-panel figure), enclaves
   - §6: Discussion (limitations and conditions of use, limitations section now Section 6.1)
   - §7: Prospects
   - Cross-references use `xr-hyper` with prefixes: main uses M-, references to S1 use S1-, S2-, S3-

2. **`supplement1.tex`** (8 pages, method-only):
   - S1.1–S1.3: Full mathematical framework (recirculation model, four layouts, numerical methods)
   - S1.4: Flow-structure measures (reference-flow evenness η, `tab:kernel_structure`)
   - S1.5: Katz–Hubbell sensitivity (`sec:kh`, results for Fig. 5d)
   - S1.6: Computational cost (`tab:cost`; bipartite 2.6 s, counts 0.7 s, MNCS 1.2 s, joint 3.1 s; replicates 2.4–3.3 s)
   - S1.7: Notation table, software (Python, DuckDB, Perron-Frobenius algorithm)
   - No corpus specifics, no results, σ self-reference flag defined in methods

3. **`supplement2.tex`** (6 pages):
   - S2.1–S2.2: Specification sensitivity (7 parameter choices: τ, ρ, t_c, ω, ε, χ, α, μ, σ with full results tables and 5 error types)
   - S2.3: Identity anomalies (99 institution corrections, 2 journal merges, moved-units table)

4. **`supplement3.tex`** (6 pages):
   - S3.1: Bootstrap methodology and results (resample, separate E/B runs)
   - S3.2: Metadata-error Monte Carlo (source, institution, reference, year_swap at measured rates)
   - S3.3: Localization of metadata errors to corpus units

**Compilation order:** `for d in supplement1 supplement2 supplement3 main; do latexmk -pdf $d; done` (run twice for cross-references to stabilize)

**Figures (16 total):**
- Main (8): fig_2 (field distribution), fig_3 (rank curves + scatters, unit effects), fig_4 (λ₂ community separation), fig_5 (parameter sensitivity τ, ρ, α, χ), fig_6 (stability over time), fig_inst_tiers (institution tiers box plots by GRAS and RePEc), fig_inst_tiers_split (split-node sharpening: E/B nodes against field-matched lists), fig_indicators (4-panel: v vs AIS, v vs MNCS, Δv vs citer standing, Δv distribution)
- Supplement 2 (6): sensitivity plots for each parameter and error type
- Supplement 3 (2): bootstrap envelope and Monte Carlo results

**Key structural changes from submitted version (25 pages + 2 supplements):**
- TikZ schematic in §2 replaced by 2×2 block matrix display (more compact, allows inclusion in model-in-brief section)
- σ self-reference flag added to parameters table (Section S1 methods); computed for 3 test runs in Supplement 2
- Institution validation is now primary result (§5, restructured), with three new figures (tiers, split-node, indicators)
- Sensitivity and uncertainty separated: §4 (sensitivity choices with error bands) vs §3 (error propagation and identities)
- Computation cost moved to table (Supplement 1 `tab:cost`) rather than narrative
- Katz–Hubbell sensitivity moved to Supplement 1 to stay within QSS 8,000-word guide for main text
- 1,000-replicate bootstrap with ω=0 replicates (zero-error replicate reproduces baseline exactly to ≤1e-11 dex)
- Finance/accounting rule (≥2 of 4 signals): E or A journals become B; 4 economics exceptions kept

**Conventions (critical):**
- $C_{ij}$ = attention from $i$ (citing, row) to $j$ (cited, column); row sum = references given out
- This is the transpose of economist's convention but consistent with most non-economics bibliometrics
- Prefer "reference" over "citation" unless precise
- Layout notation: $SS$, $II$, bip, joint (not S/I/B/J); "journal", not "source", in the text
- Cross-reference prefixes: S1-, S2-, S3- for supplements within main; M-, S1-, S2-, S3- in supplements
- Do not read any folder named `zarchive`, `archive`, or `ARCHIVE`

**Bibliography:**
- `extra_refs.bib` (tracked, exception in `.gitignore`): references not yet in Zotero (Gaston 1978, Mahbuba & Rousseau 2011, GRAS, RePEc, SCImago, UTD). Move into Zotero when convenient.

## Katz-Hubbell work-level ranking
`spectral_ranking_works/rank_works_katz_hubbell.py` — run after baseline spectral ranking.
Uses Google-matrix power iteration (α=0.85, uniform prior) on the work-work citation matrix.
KH distribution is heavy-tailed (min≈0.84, median=1, max≈3400×median) so **median is the preferred aggregation** for source and institution comparisons; mean is dominated by special-issue outliers.

Output (`$WORKING/work_rankings/`):
- `work_rankings_katz_hubbell.parquet` — work_idx, v_kh, out_weight
- `source_rankings_katz_hubbell.parquet` — source_idx, n_works, v_median, v_uniform, v_degree
- `institution_rankings_katz_hubbell.parquet` — institution_idx, n_works, v_median, v_uniform, v_degree

Script prints spectral-vs-KH comparison tables for top-60 sources and top-50 institutions at end of run.

## OpenAlex disambiguation errors
Known confirmed errors in corpus (wrong institution absorbing papers from a famous namesake):
- **John Brown University** (inst_idx=175594653) ← Brown University papers; OA `display_name_alternatives` is empty, so not auto-detectable
- **Universidad del Noreste** (inst_idx=87182695, MX) ← Northeastern University papers; `display_name_alternatives` contains "Northeastern University"

Detection algorithm: flag corpus institutions whose `display_name_alternatives` contains the exact `display_name` of another corpus institution with >2× the works. Catches alias-based errors; name-similarity errors (John Brown) require manual inspection of suspicious spectral ranks with low KH median ranks.

## Anomalous institution rankings (not errors)
- **University of Puerto Rico System** (inst_idx=200399037) — ranks 8th in combined EB II (v≈4.78). **Not an OA error.** High rank is a single-researcher effect: Justin Paul (researcher) holds a genuine UPR affiliation and is an extremely prolific, highly-cited SLR methodology author. His papers drive the anomalous h-index (333) and citation count (975k) for this institution. Flag in institution ranking interpretation but do not exclude from corpus.

## Machines
Two home Linux machines plus HPC. Code and LaTeX sync via GitHub. Data moves via portable SSD.
`spectral_ranking_works/rank_works_katz_hubbell.py` — run after baseline spectral ranking.
Uses Google-matrix power iteration (α=0.85, uniform prior) on the work-work citation matrix.
KH distribution is heavy-tailed (min≈0.84, median=1, max≈3400×median) so **median is the preferred aggregation** for source and institution comparisons; mean is dominated by special-issue outliers.

Output (`$WORKING/work_rankings/`):
- `work_rankings_katz_hubbell.parquet` — work_idx, v_kh, out_weight
- `source_rankings_katz_hubbell.parquet` — source_idx, n_works, v_median, v_uniform, v_degree
- `institution_rankings_katz_hubbell.parquet` — institution_idx, n_works, v_median, v_uniform, v_degree

Script prints spectral-vs-KH comparison tables for top-60 sources and top-50 institutions at end of run.

## OpenAlex disambiguation errors
Known confirmed errors in corpus (wrong institution absorbing papers from a famous namesake):
- **John Brown University** (inst_idx=175594653) ← Brown University papers; OA `display_name_alternatives` is empty, so not auto-detectable
- **Universidad del Noreste** (inst_idx=87182695, MX) ← Northeastern University papers; `display_name_alternatives` contains "Northeastern University"

Detection algorithm: flag corpus institutions whose `display_name_alternatives` contains the exact `display_name` of another corpus institution with >2× the works. Catches alias-based errors; name-similarity errors (John Brown) require manual inspection of suspicious spectral ranks with low KH median ranks.

## Anomalous institution rankings (not errors)
- **University of Puerto Rico System** (inst_idx=200399037) — ranks 8th in combined EB II (v≈4.78). **Not an OA error.** High rank is a single-researcher effect: Justin Paul (researcher) holds a genuine UPR affiliation and is an extremely prolific, highly-cited SLR methodology author. His papers drive the anomalous h-index (333) and citation count (975k) for this institution. Flag in institution ranking interpretation but do not exclude from corpus.

## Machines
Two home Linux machines plus HPC. Code and LaTeX sync via GitHub. Data moves via portable SSD.
