<!-- Copy of the Claude Code plan file (~/.claude/plans/before-we-start-revising-warm-peacock-*.md), kept in the project. Update both together. -->

# Restructure of the QSS revision paper — plan (2026-11-30)

## Context
The 2026-11-27 split into main text + two supplements left three problems the user identified:
1. Supplement 1 (maths and code) is cited in §2, before the corpus is described in §3, yet it uses OpenAlex, corpus facts and results (kernel table, KH/self-reference results, cost table, numerics "in practice" notes, snapshot sentence). It must be method-only and general.
2. There is no rule for which parameter variations are in the main text and which in a supplement.
3. Sensitivity (§4.3) and errors (§4.4) interrupt the results, which read better as one run from layouts to indicators to discussion.

In addition: the cost table goes (state timings in the text and the letter); the TikZ schematic (Fig. 1) goes; institution validation is the paper's main question (referee 1) and gets the new box-plot evidence; a self-reference flag σ is added.

Outcome: main paper + three supplements (S1 method, S2 specification sensitivity, S3 errors), main order intro → model → corpus → sensitivity and uncertainty → results → discussion → prospects.

## Settled decisions
- Three supplements: S1 framework (method only), S2 specification sensitivity, S3 errors and uncertainties (the current S2).
- Rule: the main text varies only the arrangements that are the paper's questions — layout m (§5.1), field F (§5.2), time window T (§5.3). Every analyst *choice* (τ, ρ, ω, ε, census window t_c, χ, α/μ, σ) is reported in S2, summarised in main §4.
- Kernel-structure table stays in the main text (§5.1).
- Self-reference flag σ: σ=0 keep (default), σ=1 drop.
- No cost table; no TikZ schematic.
- Institution tier figure (box plots) replaces `tab:institution_tiers`; split-node figure added; `tab:journal_tiers` kept; journal tier figure not used.

## Open decisions (ask the user before step F)
- Non-university bodies (NBER, CEPR, Federal Reserve banks, IFS, Brookings): recommended — keep in the ranking, mark † in any top-N list, quote university-only ranks beside them.
- Figure A (indicator 4-panel: v vs AIS; v vs MNCS journals; v vs MNCS institutions; Δ vs citer standing): recommended yes; drop if the figure count feels heavy.

## Target structure

| Document | Content |
|---|---|
| main §1 | Introduction; roadmap rewritten; the question "are institutional spectral rankings useful?" answered in §5.4 |
| main §2 | Model in brief → S1. No figure; 2×2 block display `C = [[C_SS, C_SI],[C_IS, C_II]]`; `tab:parameters` gains σ row and a "Varied in" column (§5.1 / §5.2 / §5.3 / S2) |
| main §3 | Corpus selection, field classification, data quality (→ S3 anomalies); OpenAlex snapshot sentence moves here from S1 Software |
| main §4 (new) | Sensitivity and uncertainty, ~500 words + `tab:sensitivity_summary`; defines the band rule (moved from §3 Data-quality paragraph) → S2, S3 |
| main §5 | Results: 5.1 layouts and flow structure (fig_3by, `tab:kernel_structure`); 5.2 economics and business (fig_3eb, `tab:link_density`, fig_3ef, finance-rule and split-node checks); 5.3 time (fig_6, `tab:survivorship`, fig_stability); 5.4 comparison with established rankings — institutions first, then journals; 5.5 enclaves |
| main §6, §7 | Discussion + limitations (cost sentence without table ref); prospects |
| S1 | Units and weights, reference matrix, σ, PF/KH resolvents, influence, bipartite layout, numerics (general), flow-structure measures (definitions only), notation, software (package versions only) |
| S2 (new) | Specification sensitivity: τ, ρ, t_c, ω, ε, χ, α/μ, σ; implementation notes on unit pruning |
| S3 | Current S2 renamed: bootstrap, Monte Carlo, curated identity anomalies |

## Steps

### A. Pipeline: σ flag and sensitivity numbers
1. `spectral_ranking/build_csr.py`: `no_self_cite` already exists; its SQL drops a row when the two journals coincide **or** the two institutions coincide — correct the docstring (it says AND).
2. `params.csv`: new column `sigma` (default 0). `spectral_ranking/run_rankings.py`: `RunParams.sigma`, `table_name()` suffix `_sigma1`, `_catalog` column (pattern of `epsilon`), pass `no_self_cite=bool(p.sigma)` to `build_csr`. Add rows `baseline-sigma1` (m=0110), `SS-only-sigma1` (m=1000), `alpha85_uniform-sigma1` (Eigenfactor-like).
3. Run only the new rows; check with `spectral_ranking/compare_rankings_db.py` that every existing `rk_*` table is unchanged.
4. New `spectral_results_analysis/sensitivity_summary.py` → `data/sensitivity_summary.csv` and `tables/table_sensitivity_summary.tex`. Rows: bootstrap and the four MC error types (from `WORKING/bootstrap_oa_errors/stage4_*`), then τ=40, ρ=1, t_c=2024, ω=1, ε=1, σ=1, α=0.85 uniform, α=0.85 prior change, χ* (joint vs joint). Columns per unit type: median Δlog v, s.d. Δlog v, median |Δlog10 rank| over the top 50 (the metric of `benchmark_institution_top10.disagreement`, imported, not copied). Reuse `plots/fig_5_stability.csv` values where they exist; extend `fig_5.report_stability` only if a variant is missing.
5. `fig_5.py`: read the σ runs from stored tables rather than recomputing (keep its current panels `fig_5a…5f_latex.pdf` for S2).

### B. LaTeX infrastructure
- `supplement2.tex` becomes "Supplement 2: Specification sensitivity" inputting new `sections/s2_sensitivity.tex`; new `supplement3.tex` ("Supplement 3: Errors and uncertainties") inputting `sections/s3_errors.tex` (`git mv sections/s2_errors.tex sections/s3_errors.tex`). Numbering S3.x via `\renewcommand{\thesection}{S3.\arabic{section}}` etc.
- `\externaldocument` lines: main gets `[S1-]`, `[S2-]`, `[S3-]`; each supplement gets `[M-]` and the other two.
- Relabel every reference to the old S2 (`S2-sec:bootstrap`, `S2-tab:oa_errors`, `S2-sec:anomalies`, …) to `S3-`; references to `S1-sec:kh`, `S1-fig:fig5d` become `S2-`; `S1-tab:kernel_structure` becomes the local `tab:kernel_structure`; `S1-tab:cost` removed.
- Compile order: `for d in supplement1 supplement2 supplement3 main; do latexmk -pdf $d; done`, twice.

### C. Supplement 1 — method only (`sections/s1_framework.tex`)
- Remove: `sec:cost` and `tab:cost`; `sec:kh` and Fig. 5d (→ S2); `tab:kernel_structure` and its pointer sentence (→ main §5.1); "In practice these steps do not remove units from the baseline…" and "always true in our investigations" (→ S2 implementation note); OpenAlex snapshot sentence in Software (→ main §3).
- Rewrite the opening of §Units as definitions ("Let 𝔖 be a set of journals…"); keep τ, windows and sentinels as symbols; remove "the baseline" from eq. (ω) and §bipartite.
- Add σ: definition (drop references between works in the same journal, and work–institution pairs whose citing and cited institutions coincide), placed with ρ and ω.
- Note that χ cancels under row normalisation in the bipartite layout and acts only in the joint layout.
- Notation table: drop "(OpenAlex sources)", T₁…T₅ and E/B/A/X (they stay in main `tab:parameters`); add σ.
- Check: `grep -niE 'openalex|corpus|baseline|2020|2024|econom|business' sections/s1_framework.tex` returns only generic uses.

### D. Supplement 2 — specification sensitivity (`sections/s2_sensitivity.tex`, new)
- Intro: the variations are choices, not noise; S3 covers noise.
- One subsection per choice, text moved from main §4.3 and S1 `sec:kh`: τ (fig_5a), ρ (fig_5b), census window t_c (fig_5c), ω (fig_5e), ε (fig_5f), α/μ (fig_5d; the KH paragraph), σ (new numbers; Eigenfactor comparison), χ (new: χ* in the joint layout; none in bipartite).
- Implementation note: unit pruning (SCC, dangling/unreferenced) removes no units from the baseline and a few from journal-only runs; primitivity checked by `eigs`.
- Full `tab:sensitivity_summary` (main §4 carries a compact version).

### E. Supplement 3 — errors (`sections/s3_errors.tex`)
- Rename only; fix cross-references (`M-sec:errors` → main §4, `M-sec:indicators` → §5.4). Intro sentence notes S2 for specification choices.

### F. Main text
- §2 `02_model_brief.tex`: delete the TikZ figure and its references; add the 2×2 block display; σ row and "Varied in" column in `tab:parameters`; χ row says "joint layout only".
- §3 `03_processing.tex`: add the snapshot/frozen-corpus sentence; Data-quality paragraph keeps corrections, moves the band rule and the bootstrap sentence to §4.
- §4 new `sections/04_sensitivity.tex`: band rule; bootstrap and MC summary (from current §4.4); specification summary (from §4.3) with the compact table; one-line comparison of scales (specification 0.1–0.3 dex s.d. > sampling 0.07–0.12 dex half-width).
- §5 `04_results.tex` → `05_results.tex`: remove §4.3/§4.4; flow paragraph cites local `tab:kernel_structure` (table moved here from S1); §5.4 rewritten institutions-first:
  - whole-institution tiers (fig_inst_tiers): π ordered on all five lists, v on GRAS Economics/Finance/RePEc;
  - split nodes (fig_inst_tiers_split): E node vs GRAS Economics 7.0→9.7, RePEc 6.1→8.7 band widths in π; Fin/Acc vs GRAS Finance 4.1→5.0; business lists measure volume;
  - disagreement scale (small table from `data/benchmark_ranking_disagreement.csv`): bootstrap 0.02 vs GRAS Economics–RePEc 0.24 vs ours (E node)–GRAS Economics 0.14;
  - top-10 note (NBER/CEPR, PSE joint appointments) per the open decision;
  - then journals: `tab:journal_tiers`, FT50/UTD24, AIS and MNCS paragraphs, `tab:indicator_agreement`, Figure A if approved.
- §6 `05_discussion.tex` → `06_discussion.tex`: cost sentence without `S1-tab:cost`; limitations reference split-node and finance results; PSE/NBER as affiliations-not-employers example.
- §7 prospects renumbered. Abstract (≤ 200 words): add institution validation sentence. Introduction roadmap rewritten for the new order and three supplements.
- Rename section files to match numbering (`git mv`), update `\input` lines in `main.tex`.

### G. Figures
- `fig_institution_tiers.py` (exists): captions; already writes `plots/fig_inst_tiers_latex.pdf`, `fig_inst_tiers_split_latex.pdf`.
- New `spectral_results_analysis/fig_indicators.py` (if Figure A approved) → `plots/fig_indicators_latex.pdf`, reading `WORKING/benchmarks/mncs_comparison_units.csv` and `benchmark_journals.csv` (AIS plotted, values not published); reuse `benchmark_journals.rma_line`.
- Main figure list after the change: fig_3by, fig_3eb, fig_3ef, fig_6, fig_stability, fig_inst_tiers, fig_inst_tiers_split, (fig_indicators), enclave_referer_v. S2: fig_5a–f. S3: boot envelope, boot ratio facet.

### H. Documents
- `QSS_RESPONSE_LETTER.md` (local): R2 — no schematic, model section rewritten, cost stated in text with the timings; R1 — institution validation (tiers, split nodes, disagreement scale, top 10); S1/S2/S3 references; σ.
- `CLAUDE.md` (Paper section: four documents, compile order, labels), `NUMBERS_CHECKLIST.md`, `PROGRESS.md`, memory, this plan and its project copy `PLAN_QSS_RESTRUCTURE.md`.
- Commit in logical pieces (pipeline σ; supplements; main text; letter not committed). Merge and push only when the user asks.

## Verification
- Pipeline: `pytest` for `spectral_ranking` tests; `compare_rankings_db.py` shows all pre-existing `rk_*` tables unchanged; σ=0 rerun of the baseline equals the stored table (≤1e-12).
- LaTeX: compile all four documents twice; `grep -c 'undefined' *.log` = 0 and no `??` in PDFs; `texcount` main ≤ current (~8,400); S1 grep check (step C) clean.
- Numbers: every number in §4 and §5.4 traced in `NUMBERS_CHECKLIST.md` to a CSV in `data/`.
- Visual check of the new figures in the compiled PDF.

## Record of findings (2026-11-30)
- Whole institutions: π tiers ordered in all five lists; v ordered for GRAS Economics, Finance, RePEc, weakly Management, flat for GRAS Business Administration (a volume ranking).
- Split nodes (`split_institution_ranking.py --fin-split`): E node sharpens GRAS Economics (π 7.0→9.7 band widths, v 4.8→6.3) and RePEc (6.1→8.7, 3.8→5.1); Fin/Acc node sharpens GRAS Finance (π 4.1→5.0, v 2.7→3.9); other-business node no better on Management (5.9 / 2.6) or Business Administration (3.9 / 1.4).
- Disagreement (median |Δlog10 rank|, top 50 of either): bootstrap 0.02 (95% 0.03); GRAS Economics vs RePEc 0.24; GRAS Management vs Business Administration 0.64; ours π vs GRAS Economics 0.23; E node vs GRAS Economics 0.14; E node vs RePEc 0.32.
- Top 10: GRAS Economics top 10 all in our top 13 by π (rank intervals ±1–2). RePEc adds World Bank (99), IMF (70), PSE (256: 82% of PSE authorships also list Paris 1/CNRS/EHESS — joint appointments, not an error).
- Matcher fixed (alias final; Binghamton, Osaka, Guangdong aliases); 61 prefix matches checked correct.
- Non-university bodies: 2 of our top 10 by π, 4 of the top 10 by v, 16 of the top 50 by v (central banks, small a_p).

---

# (Earlier plan, deferred) Minimal Zenodo deposit
Kept for later; update before use: the error studies are now on `econ_bus_rev` with ω=0 (not the locked `econ_bus` with ω=1), and σ runs and the `_fin` split tables are new.

- Deposit 1 (CC-BY 4.0): `econbus_v_scores.csv.gz` (one row per run × unit: run descriptors, unit attributes, π, v, rank; MC quantile rows; enclave columns), `econbus_baseline_flows.csv.gz` (ρ=0, ω=0 C blocks, ~3.2M rows), README, correction CSVs.
- Scripts: `export_zenodo.py` (iterate `util.load_runs()`, `run_rankings.table_name()`; import ad hoc variants from `fig_3ef`/`fig_5`), `check_zenodo.py` (v matches stored tables ≤1e-12; recompute from flows ≤1e-9). Output to `WORKING/zenodo/`.
- Draft DAS: scores, error bands and the baseline flow matrix on Zenodo; corpus from the February 2026 OpenAlex snapshot (CC0); registry inputs and AIS not redistributed (licences).
- Code release (plan only): separate MIT repo `econbus-spectral` — Tier A (recompute v from flows), Tier B (corpus → v, needs Deposit 2). Deposit 2 (deferred): frozen corpus parquets without author names, ~1.2 GB, CC0.
