"""
fig_institution_tiers.py — Influence by tier of external rankings, as box plots.

QSS revision, referee 1 ("institutional rankings are never benchmarked"). Institutions are
the primary validation object; journals are secondary.

Figures (plots/):
  fig_inst_tiers_latex.pdf        whole institutions: log pi (top) and log v (bottom) by tier of
                                  GRAS Economics, Finance, Management, Business Administration and RePEc
  fig_inst_tiers_split_latex.pdf  split institution nodes against the field-matched lists:
                                  E node vs GRAS Economics and RePEc; finance/accounting node (F)
                                  vs GRAS Finance; other-business node (B) vs GRAS Management and
                                  Business Administration. Without an F split, the B node is used
                                  for all three business lists.
  fig_journal_tiers_latex.pdf     journals: log v by tier of AJG, ABDC, AIS/SJR/RePEc quartiles

Boxes: interquartile range; line: median; whiskers 1.5 x IQR; every matched unit is drawn as a
faint point. Red bar: one band width (twice the median half-width of the bootstrap interval of
log v). Split nodes have no bootstrap; the whole-institution band width is shown, and grey
diamonds mark the whole-institution medians of the same tiers.

Reads: WORKING/rankings.duckdb (baseline), WORKING/revision.duckdb (instsplit_nodes_*, from
spectral_ranking/split_institution_ranking.py), WORKING/bootstrap_oa_errors/stage4_resample,
data/benchmark_institutions_matches.csv (benchmark_institutions.py),
WORKING/benchmarks/benchmark_journals.csv (benchmark_journals.py).

Usage:
  ECONBUS_CONFIG=config.rev.yaml .venv/bin/python spectral_results_analysis/fig_institution_tiers.py
      [--split-tag '']      # E/B/A/X split instead of the default E/Fin-Acc/B/A/X
"""

import argparse
import sys
from pathlib import Path

import duckdb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from util import load_config, load_runs
from benchmark_institutions import bands, tier_of, RANK_TIERS
from benchmark_journals import TIERS

INST_LISTS = ['GRAS Economics', 'GRAS Finance', 'GRAS Management',
              'GRAS Business Administration', 'RePEc']
SHORT = {'GRAS Business Administration': 'GRAS Bus. Admin.', 'GRAS Management': 'GRAS Management'}
COLORS = {'lpi': 'tab:blue', 'lv': 'tab:orange'}
NODE_LABEL = {'E': 'E', 'F': 'Fin/Acc', 'B': 'B'}


def boxes(ax, groups, labels, color, ref=None):
    rng = np.random.default_rng(1)
    pos = [k for k, g in enumerate(groups) if len(g) > 0]
    for k in pos:
        y = groups[k]
        ax.scatter(k + rng.uniform(-0.22, 0.22, len(y)), y, s=5, color=color, alpha=0.45,
                   lw=0, zorder=1)
    ax.boxplot([groups[k] for k in pos], positions=pos, widths=0.6, whis=1.5, showfliers=False,
               patch_artist=True, zorder=2,
               boxprops=dict(facecolor='none', edgecolor='k', lw=1.1),
               medianprops=dict(color='k', lw=1.8), whiskerprops=dict(color='k', lw=0.9),
               capprops=dict(color='k', lw=0.9))
    if ref is not None:
        ax.plot(range(len(ref)), ref, 'D', ms=4, mfc='none', mec='0.45', mew=1.0, zorder=3)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
    ax.tick_params(axis='y', labelsize=7)
    ax.grid(axis='y', lw=0.3, alpha=0.5)
    ax.set_xlim(-0.6, len(labels) - 0.1)


def scalebar(ax, bw, n):
    lo, hi = ax.get_ylim()
    top = hi - 0.04 * (hi - lo)
    ax.plot([n - 0.45] * 2, [top - bw, top], color='crimson', lw=2.5)


def load(paths, split_tag):
    bl = next(r for r in load_runs() if r['label'] == 'baseline')
    tag = f"{bl['run_code']}_{bl['fx']}_tauU{bl['tau_u']}_tauS{bl['tau_s']}"
    rk = duckdb.connect(str(paths.working / 'rankings.duckdb'), read_only=True)
    d = rk.execute(f"SELECT unit_idx, v, pi FROM rk_{tag}_vartau_rho0_m0110_chi50_alpha100 "
                   f"WHERE unit_type='U'").df().set_index('unit_idx')
    d = d.join(bands(paths.working / 'bootstrap_oa_errors' / 'stage4_resample'))
    d['hw'] = d.hw.fillna(d.hw.median())
    d['lv'] = np.log10(d.v)
    d['lpi'] = np.log10(d.pi / d.pi.sum())
    sfx = f'_{split_tag}' if split_tag else ''
    nodes = duckdb.connect(str(paths.working / 'revision.duckdb'), read_only=True).execute(
        f"SELECT inst, field, pi, a_p, v FROM instsplit_nodes_{tag}_rho0_m0110_chi50_alpha100{sfx}"
    ).df()
    nodes['lpi'] = np.log10(nodes.pi / nodes.pi.sum())
    nodes['lv'] = np.log10(nodes.v)
    node = {f: g.set_index('inst') for f, g in nodes.groupby('field')}
    e = pd.read_csv(paths.data / 'benchmark_institutions_matches.csv')
    e = e.dropna(subset=['institution_idx'])
    e['institution_idx'] = e.institution_idx.astype('int64')
    return d, node, e


def tiered(e, lst, frame):
    kind = 'RePEc' if lst == 'RePEc' else 'GRAS'
    best = e[e.list == lst].groupby('institution_idx').ext_rank.min()
    y = frame.join(best.rename('ext_rank'), how='inner')
    y['tier'] = y.ext_rank.map(lambda r: tier_of(r, kind))
    return y, [lab for _, _, lab in RANK_TIERS[kind] if (y.tier == lab).any()]


def inst_figure(e, d, panels, bw, note, out):
    fig, axes = plt.subplots(2, len(panels), figsize=(11, 5.2), sharey='row', sharex='col')
    for j, (title, lst, frame) in enumerate(panels):
        y, tiers = tiered(e, lst, frame)
        yw = None if frame is d else tiered(e, lst, d)[0]
        for i, col in enumerate(['lpi', 'lv']):
            ref = None if yw is None else [yw.loc[yw.tier == t, col].median() for t in tiers]
            boxes(axes[i, j], [y.loc[y.tier == t, col].to_numpy() for t in tiers], tiers,
                  COLORS[col], ref)
        axes[0, j].set_title(f"{title}\n(n={len(y)})", fontsize=8)
    for j, (_, lst, frame) in enumerate(panels):
        n = len(tiered(e, lst, frame)[1])
        for i in range(2):
            scalebar(axes[i, j], bw, n)
    axes[0, 0].set_ylabel(r'$\log\,\pi$ (total influence)', fontsize=8)
    axes[1, 0].set_ylabel(r'$\log\,v$ (influence per work)', fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.91, bottom=0.15, wspace=0.08, hspace=0.06)
    fig.text(0.07, 0.005, note, fontsize=7)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print('written', out)


def journal_figure(paths, out):
    J = pd.read_csv(paths.working / 'benchmarks' / 'benchmark_journals.csv')
    J = J[J.model == 'bipartite']
    fig, axes = plt.subplots(1, len(TIERS), figsize=(11, 3.2), sharey=True)
    for ax, (lst, tiers) in zip(axes, TIERS.items()):
        y = J[J[lst].isin(tiers)]
        boxes(ax, [y.loc[y[lst] == t, 'lv'].to_numpy() for t in tiers], tiers, COLORS['lv'])
        ax.set_title(f"{lst} (n={len(y)})", fontsize=8)
    for ax, (lst, tiers) in zip(axes, TIERS.items()):
        scalebar(ax, 2 * J[J[lst].isin(tiers)].hw.median(), len(tiers))
    axes[0].set_ylabel(r'$\log\,v$', fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.18, wspace=0.08)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print('written', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split-tag', default='fin',
                    help="suffix of the split tables: 'fin' (E/Fin-Acc/B/A/X, default) or '' (E/B/A/X)")
    args = ap.parse_args()
    matplotlib.use('Agg')
    paths = load_config()
    d, node, e = load(paths, args.split_tag)
    bw = 2 * d.hw.median()
    box_note = ('Boxes: interquartile range; line: median; whiskers: 1.5 x IQR; points: matched '
                'institutions; red bar: one band width (twice the median bootstrap half-width).')
    inst_figure(e, d, [(SHORT.get(l, l), l, d) for l in INST_LISTS], bw, box_note,
                paths.plots / 'fig_inst_tiers_latex.pdf')
    fin = 'F' if 'F' in node else 'B'
    panels = [('E node: GRAS Economics', 'GRAS Economics', node['E']),
              ('E node: RePEc', 'RePEc', node['E']),
              (f'{NODE_LABEL[fin]} node: GRAS Finance', 'GRAS Finance', node[fin]),
              ('B node: GRAS Management', 'GRAS Management', node['B']),
              ('B node: GRAS Bus. Admin.', 'GRAS Business Administration', node['B'])]
    split_note = ('Institutions split by the field of the journal of each work'
                  + (' (Fin/Acc: finance and accounting journals; B: other business). '
                     if fin == 'F' else '. ')
                  + 'Grey diamonds: whole-institution medians; red bar: whole-institution band width.')
    inst_figure(e, d, panels, bw, split_note, paths.plots / 'fig_inst_tiers_split_latex.pdf')
    journal_figure(paths, paths.plots / 'fig_journal_tiers_latex.pdf')


if __name__ == '__main__':
    main()
