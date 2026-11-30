"""
sensitivity_summary.py — One table of specification sensitivity and error-study spread.

QSS revision (main §4, Supplement 2). Every row is measured against the baseline on the
units the two runs share, separately for journals (S) and institutions (I):

  Specification choices (stored rk_* tables, one params.csv row each):
    tau=40, rho=1, census window 2024 only, omega=1, epsilon=1, sigma=1,
    alpha=0.85 with uniform prior, prior change at alpha=0.85 (unit-scaled vs uniform),
    sigma=1 at alpha=0.85 (Eigenfactor-like), chi* in the joint layout (vs chi=0.5 joint)
    columns: median and s.d. of dlog10 v, robust s.d. (1.4826 x MAD), number of units with
    |dlog10 v| > 1; median |dlog10 rank| over the top 50 of either. Units with v = 0 in
    either run (sigma=1 leaves a few journals unreferenced) are excluded and counted.
  Error studies (WORKING/bootstrap_oa_errors/stage4_<filter>, 1,000 replicates each):
    resample (bootstrap over works), year_swap, source, institution, reference
    columns: median half-width of the 95% interval of log10 v; median over replicates of
    the median |dlog10 rank| (top 50 of either) between replicate and baseline

The rank metric is benchmark_institution_top10.disagreement, so the rows compare directly
with the disagreement between external rankings (data/benchmark_ranking_disagreement.csv).
Sentinel units (unit_idx 1, epsilon=1 run) are excluded.

Output: data/sensitivity_summary.csv

Usage:
  ECONBUS_CONFIG=config.rev.yaml .venv/bin/python spectral_results_analysis/sensitivity_summary.py
"""

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / 'spectral_ranking'))
from util import load_config
from run_rankings import runs_from_csv, table_name
from benchmark_institution_top10 import disagreement

# (row label, variant run label, reference run label)
SPEC = [
    ('tau_I = tau_S = 40',             'tau40',                  'baseline'),
    ('rho = 1 (full reference counts)', 'rho1',                  'baseline'),
    ('census window 2024 only',        'census1yr',              'baseline'),
    ('omega = 1 (equal institution shares)', 'baseline-direct',  'baseline'),
    ('epsilon = 1 (sentinel units)',   'baseline-eps',           'baseline'),
    ('sigma = 1 (no self-references)', 'baseline-sigma1',        'baseline'),
    ('alpha = 0.85, uniform prior',    'alpha85_uniform',        'baseline'),
    ('prior: unit-scaled vs uniform (alpha = 0.85)', 'alpha85_unit_scaled', 'alpha85_uniform'),
    ('sigma = 1 at alpha = 0.85',      'alpha85_uniform-sigma1', 'alpha85_uniform'),
    ('sigma = 1, journal-only layout', 'SS-only-sigma1',         'SS-only'),
    ('chi* vs chi = 0.5 (joint layout)', 'full-joint-chi-star',  'full-joint'),
]
ERRORS = [('bootstrap over works', 'resample'), ('publication-year errors', 'year_swap'),
          ('journal misattribution', 'source'), ('institution misattribution', 'institution'),
          ('reference misattribution', 'reference')]
BOOT_STEP = 10


def load_run(db, label, runs):
    t = table_name(runs[label])
    d = db.execute(f"SELECT unit_idx, unit_type, v FROM {t} WHERE unit_idx != 1").df()
    return {u: g.set_index('unit_idx').v for u, g in d.groupby('unit_type')}


def main():
    paths = load_config()
    runs = {p.label: p for p in runs_from_csv()}
    db = duckdb.connect(str(paths.working / 'rankings.duckdb'), read_only=True)
    rows = []
    for name, var, ref in SPEC:
        a, b = load_run(db, ref, runs), load_run(db, var, runs)
        for u, lab in [('S', 'journals'), ('U', 'institutions')]:
            if u not in a or u not in b:
                continue
            x, y = a[u], b[u]
            c = x.index.intersection(y.index)
            pos = (x[c] > 0) & (y[c] > 0)        # sigma=1 leaves a few unreferenced units at v=0
            n_zero = int((~pos).sum())
            c = c[pos.to_numpy()]
            dl = np.log10(y[c]) - np.log10(x[c])
            rows.append(dict(kind='specification', row=name, units=lab, n=len(c), n_zero_v=n_zero,
                             median_dlogv=float(dl.median()), sd_dlogv=float(dl.std()),
                             robust_sd_dlogv=float(1.4826 * (dl - dl.median()).abs().median()),
                             n_abs_dlogv_gt1=int((dl.abs() > 1).sum()),
                             halfwidth_logv=np.nan,
                             median_abs_dlog10_rank=disagreement(x[c], True, y[c], True)[1]))
    base = load_run(db, 'baseline', runs)
    for name, flt in ERRORS:
        folder = paths.working / 'bootstrap_oa_errors' / f'stage4_{flt}'
        meta = json.loads((folder / 'meta.json').read_text())
        for u, key, ids_key, lab in [('S', 'v_s_boot.npy', 'source_ids', 'journals'),
                                     ('U', 'v_u_boot.npy', 'inst_ids', 'institutions')]:
            vb = np.load(folder / key)
            ids = np.asarray(meta[ids_key], dtype='int64')
            with np.errstate(divide='ignore', invalid='ignore'):
                lv = np.log10(np.where(vb > 0, vb, np.nan))
            hw = (np.nanpercentile(lv, 97.5, axis=0) - np.nanpercentile(lv, 2.5, axis=0)) / 2
            x = base[u].reindex(ids)
            ms = [disagreement(x, True, pd.Series(vb[r], index=ids).where(lambda s: s > 0), True)[1]
                  for r in range(0, vb.shape[0], BOOT_STEP)]
            rows.append(dict(kind='error study', row=name, units=lab, n=len(ids),
                             median_dlogv=np.nan, sd_dlogv=np.nan,
                             halfwidth_logv=float(np.nanmedian(hw)),
                             median_abs_dlog10_rank=float(np.median(ms))))
    df = pd.DataFrame(rows)
    df.to_csv(paths.data / 'sensitivity_summary.csv', index=False)
    pd.set_option('display.width', 200)
    print(df.round(3).to_string(index=False))
    print('written', paths.data / 'sensitivity_summary.csv')


if __name__ == '__main__':
    main()
