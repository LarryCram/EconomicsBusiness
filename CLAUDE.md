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
- **Planned restructure (2026-11-30, not yet executed): see `PLAN_QSS_RESTRUCTURE.md`.** Three supplements (S1 method only — no OpenAlex, corpus facts or results; S2 specification sensitivity; S3 errors), new self-reference flag σ (0 keep, 1 drop), no TikZ schematic, no cost table, institution tier box plot replaces `tab:institution_tiers`.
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

**Three documents since the 2026-11-27 restructure** (QSS revision), sharing `preamble.tex`:
- `main.tex` — the paper: §1 introduction, §2 model in brief (`02_model_brief.tex`, TikZ schematic, parameter table), §3 corpus + "Data quality" paragraph, §4 results (flow structure summary, E/B, time, sensitivity `sec:sensitivity`, error summary `sec:errors`, comparison with AIS and MNCS `sec:indicators` + `tab:indicator_agreement`, enclaves), §5 discussion, §6 prospects.
- `supplement1.tex` → `sections/s1_framework.tex`: full mathematical framework (the old §2), numerics, reference-flow evenness (η, `tab:kernel_structure`), Katz–Hubbell and self-reference sensitivity (`sec:kh`, Fig. 5d), computational cost (`tab:cost`), notation table, software. Numbered S1.x.
- `supplement2.tex` → `sections/s2_errors.tex`: bootstrap, metadata-error Monte Carlo, curated identity anomalies (`sec:anomalies`, correction and moved-units tables). Numbered S2.x.
- Main-text §4 also has `sec:fields` (E/B, finance-rule and split-node checks), `tab:survivorship` (§4.2), `tab:journal_tiers` and `tab:institution_tiers` (§4.5); §5 ends with `sec:limitations`. Layout superscripts are $SS$, $II$, bip, joint (not S/I/B/J); "journal", not "source", in the text.
- `extra_refs.bib` (tracked, exception in `.gitignore`) holds references not yet in Zotero (Gaston 1978, Mahbuba & Rousseau 2011, GRAS, RePEc, SCImago, UTD); move them into Zotero when convenient.
- Cross-references use `xr-hyper` with prefixes `S1-`, `S2-` (in main) and `M-` (in supplements). Compile all three twice: `for d in supplement1 supplement2 main; do latexmk -pdf $d; done` (then again).

**Convention (critical):** $C_{ij}$ = attention from $i$ (citing, row) to $j$ (cited, column). Row sum = references given out. This is the transpose of economist's convention but consistent with most non-economics bibliometrics. Prefer "reference" over "citation" unless it is precise. Do not read any folder named `zarchive`, `archive`, or `ARCHIVE`.

## LaTeX audit
`ERRORS.md` (project root) lists 12 open issues. Key unresolved ones:
- **field_eb mismatch**: Section 3 describes wrong thresholds (≥3) vs actual code (`econ_score + bus_score < 2` for X, dominance for E/B) — must rewrite
- **ε sensitivity gap**: Section 4 promises ε sensitivity but has no result; `fig_5f_latex.pdf` exists but is never cited
- **"exogenous sources" undefined**: Section 5 uses the term without definition; ext_balance analysis exists in code but not in paper
- **Missing `\cite{}`**: `04_results.tex` line 177 has `{efronBootstrapMethodsAnother1992}` without `\cite{}`
- **Enclave count**: "five enclaves" but six are listed; typo "intiguing"

Previously resolved: text corruption fixed, [FILL] placeholders removed, 04_results_.tex moved to zarchive.

## Current paper status
(The section list below predates the 2026-11-27 split into paper + two supplements; see "Paper" above.)
- `main.tex` compiles cleanly
- Section 1 (introduction): complete
- Section 2 (mathematical framework and computational summary): complete
- Section 3 (corpus selection): complete but field_eb classification paragraph describes wrong thresholds
- Section 4 (results): complete but ε sensitivity paragraph missing; \cite{efron} broken
- Section 5 (discussion): substantial content present; "exogenous sources" undefined; Critique paragraph stub only
- Section 6 (prospects): "[Placeholder.]" only
- Section 7 (addenda): empty, commented out in main.tex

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
