"""
benchmark_institution_top10.py — Top-10 lists and the scale of disagreement between rankings.

QSS revision, referee 1 (institution validation). Referees will look at the scatter of
institutions within each tier of an external ranking. This script asks whether that
scatter is noise in our ranking or disagreement between ranking definitions.

1. Top 10 of each external list (GRAS Economics, Finance, Management, Business
   Administration; RePEc) with our ranks among all institutions: total influence pi,
   pi of the field-matched split node (E for GRAS Economics and RePEc, Fin/Acc for GRAS
   Finance, other business for GRAS Management and Business Administration) and
   influence per work v, with 95% bootstrap rank intervals for pi and v.
2. Our top 10 by pi and by v (whole institutions), with bootstrap rank intervals,
   institution type and each external rank.
3. Disagreement between two rankings: median |log10(rank_a / rank_b)| over the
   institutions in the top 50 of either ranking, both re-ranked within the institutions
   they share (average ranks for ties; GRAS ranks below 50 are bands). Computed for
   external pairs, for ours against each list, and for bootstrap replicates of ours
   against our baseline (sampling noise on the same scale).

Bootstrap pi ranks use pi proportional to v x a_p with the baseline work counts, which the
work-resampling bootstrap leaves unchanged.

Reads: WORKING/rankings.duckdb, WORKING/revision.duckdb (instsplit_nodes_*_fin from
split_institution_ranking.py --fin-split), WORKING/bootstrap_oa_errors/stage4_resample,
data/benchmark_institutions_matches.csv (benchmark_institutions.py).

Outputs:
  data/benchmark_institutions_top10_external.csv
  data/benchmark_institutions_top10_ours.csv
  data/benchmark_ranking_disagreement.csv

Usage:
  ECONBUS_CONFIG=config.rev.yaml .venv/bin/python spectral_results_analysis/benchmark_institution_top10.py
"""

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from util import load_config
from fig_institution_tiers import load

LISTS = ['GRAS Economics', 'RePEc', 'GRAS Finance', 'GRAS Management',
         'GRAS Business Administration']
NODE = {'GRAS Economics': 'E', 'RePEc': 'E', 'GRAS Finance': 'F',
        'GRAS Management': 'B', 'GRAS Business Administration': 'B'}
K_TOP = 50
BOOT_STEP = 10          # every 10th replicate for the disagreement noise (100 replicates)


def ranks(x: pd.Series) -> pd.Series:
    """1 = largest; NaN stays NaN."""
    x = x.dropna()
    return pd.Series(rankdata(-x.to_numpy(), method='min'), index=x.index)


def boot_rank_intervals(x: np.ndarray, ids: np.ndarray) -> pd.DataFrame:
    rk = np.full_like(x, np.nan)
    for r in range(x.shape[0]):
        ok = np.isfinite(x[r]) & (x[r] > 0)
        rk[r, ok] = rankdata(-x[r, ok], method='min')
    return pd.DataFrame({'lo': np.nanpercentile(rk, 2.5, axis=0),
                         'hi': np.nanpercentile(rk, 97.5, axis=0)}, index=ids)


def disagreement(a: pd.Series, a_high: bool, b: pd.Series, b_high: bool, k=K_TOP):
    common = a.dropna().index.intersection(b.dropna().index)
    ra = pd.Series(rankdata(-a[common] if a_high else a[common], method='average'), index=common)
    rb = pd.Series(rankdata(-b[common] if b_high else b[common], method='average'), index=common)
    sel = (ra <= k) | (rb <= k)
    return len(common), float(np.median(np.abs(np.log10(ra[sel] / rb[sel]))))


def main():
    paths = load_config()
    d, _, e = load(paths, '')
    _, node, _ = load(paths, 'fin')
    t = duckdb.connect(str(paths.working / 'rankings.duckdb'), read_only=True).execute(
        "SELECT unit_idx, a_p FROM rk_20242024_EBAX_tauU20_tauS10_vartau_rho0_m0110_chi50_alpha100 "
        "WHERE unit_type='U'").df().set_index('unit_idx')
    d['a_p'] = t.a_p
    ci = pd.read_parquet(paths.parquet / 'corpus_institutions.parquet').set_index('institution_idx')

    R = pd.DataFrame({'pi': ranks(d.pi), 'v': ranks(d.v)})
    for f in 'EFB':
        R[f'pi_{f}'] = ranks(node[f].pi.reindex(d.index))

    boot = paths.working / 'bootstrap_oa_errors' / 'stage4_resample'
    meta = json.loads((boot / 'meta.json').read_text())
    vb = np.load(boot / 'v_u_boot.npy')
    ids = np.asarray(meta['inst_ids'], dtype='int64')
    a = d.a_p.reindex(ids).to_numpy()
    ci_pi = boot_rank_intervals(vb * a, ids)
    ci_v = boot_rank_intervals(vb, ids)

    best = {l: e[e.list == l].groupby('institution_idx').ext_rank.min() for l in LISTS}
    raw = pd.read_csv(paths.data / 'benchmark_institutions_matches.csv')

    # 1. external top 10
    rows = []
    for l in LISTS:
        top = raw[raw.list == l].sort_values('ext_rank').drop_duplicates('ext_name').head(10)
        for r in top.itertuples():
            i = int(r.institution_idx) if pd.notna(r.institution_idx) else None
            f = NODE[l]
            rows.append(dict(
                list=l, ext_rank=r.ext_rank, ext_name=r.ext_name, institution_idx=i,
                oa_name=ci.institution_name.get(i) if i else None,
                type=ci.type.get(i) if i else None,
                rank_pi=R.pi.get(i), rank_pi_lo=ci_pi.lo.get(i), rank_pi_hi=ci_pi.hi.get(i),
                node=f, rank_pi_node=R[f'pi_{f}'].get(i),
                rank_v=R.v.get(i), rank_v_lo=ci_v.lo.get(i), rank_v_hi=ci_v.hi.get(i)))
    ext = pd.DataFrame(rows)
    ext.to_csv(paths.data / 'benchmark_institutions_top10_external.csv', index=False)

    # 2. our top 10
    rows = []
    for col, cint in [('pi', ci_pi), ('v', ci_v)]:
        for i in R[col].sort_values().head(10).index:
            rows.append(dict(by=col, rank=R.loc[i, col], rank_lo=cint.lo.get(i),
                             rank_hi=cint.hi.get(i), institution_idx=i,
                             name=ci.institution_name.get(i), type=ci.type.get(i),
                             a_p=round(d.a_p[i], 1),
                             **{f'rank_{l}': best[l].get(i) for l in LISTS}))
    ours = pd.DataFrame(rows)
    ours.to_csv(paths.data / 'benchmark_institutions_top10_ours.csv', index=False)

    # 3. disagreement scale
    mine = {'ours pi': d.pi, 'ours v': d.v,
            'ours E-node pi': node['E'].pi.reindex(d.index),
            'ours Fin/Acc-node pi': node['F'].pi.reindex(d.index),
            'ours B-node pi': node['B'].pi.reindex(d.index)}
    rows = []
    for x, y in [('GRAS Economics', 'RePEc'), ('GRAS Economics', 'GRAS Finance'),
                 ('GRAS Finance', 'GRAS Management'),
                 ('GRAS Management', 'GRAS Business Administration')]:
        n, m = disagreement(best[x], False, best[y], False)
        rows.append(dict(kind='external vs external', a=x, b=y, n_common=n, median_abs_dlog10_rank=m))
    for o, l in [('ours pi', 'GRAS Economics'), ('ours E-node pi', 'GRAS Economics'),
                 ('ours v', 'GRAS Economics'), ('ours pi', 'RePEc'), ('ours E-node pi', 'RePEc'),
                 ('ours v', 'RePEc'), ('ours pi', 'GRAS Finance'),
                 ('ours Fin/Acc-node pi', 'GRAS Finance'), ('ours pi', 'GRAS Management'),
                 ('ours B-node pi', 'GRAS Management'), ('ours pi', 'GRAS Business Administration'),
                 ('ours B-node pi', 'GRAS Business Administration')]:
        n, m = disagreement(mine[o], True, best[l], False)
        rows.append(dict(kind='ours vs external', a=o, b=l, n_common=n, median_abs_dlog10_rank=m))
    pi0 = d.pi.reindex(ids)
    for l in LISTS:
        keep = pd.Index(ids).isin(best[l].index)
        ms = [disagreement(pi0[keep], True, pd.Series(vb[r] * a, index=ids)[keep], True)[1]
              for r in range(0, vb.shape[0], BOOT_STEP)]
        rows.append(dict(kind='bootstrap replicate vs baseline', a='ours pi (replicate)',
                         b=f'ours pi (baseline), institutions matched to {l}',
                         n_common=int(keep.sum()), median_abs_dlog10_rank=float(np.median(ms)),
                         q975=float(np.percentile(ms, 97.5))))
    dis = pd.DataFrame(rows)
    dis.to_csv(paths.data / 'benchmark_ranking_disagreement.csv', index=False)

    pd.set_option('display.width', 220)
    pd.set_option('display.max_colwidth', 45)
    print(ext[['list', 'ext_rank', 'ext_name', 'rank_pi', 'rank_pi_lo', 'rank_pi_hi', 'node',
               'rank_pi_node', 'rank_v']].to_string(index=False))
    print(ours[['by', 'rank', 'rank_lo', 'rank_hi', 'name', 'type', 'a_p']].to_string(index=False))
    print(dis.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
