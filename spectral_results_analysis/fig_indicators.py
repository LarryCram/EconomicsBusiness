"""
fig_indicators.py — Influence v against established indicators (QSS revision, §5.4).

Four panels, log-log:
  (a) journals: v against the Article Influence Score (JCR 2024), reduced-major-axis line,
      points classed in band / near / far about the line (benchmark_journals.ais_summary)
  (b) journals: v against field-normalised MNCS on the same corpus, coloured by citer standing
  (c) institutions: as (b)
  (d) Delta = log v - log MNCS against citer standing, journals and institutions

AIS values are licensed: they are plotted, not published. Reads
WORKING/benchmarks/benchmark_journals.csv (benchmark_journals.py) and
WORKING/benchmarks/mncs_comparison_units.csv (mncs_comparison.py).

Output: plots/fig_indicators_latex.pdf

Usage:
  ECONBUS_CONFIG=config.rev.yaml .venv/bin/python spectral_results_analysis/fig_indicators.py
"""

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from util import load_config
from benchmark_journals import ais_summary, rma_line

CLASS_COL = {'in': '#1b9e77', 'near': '#7570b3', 'far': '#d95f02'}


def main():
    matplotlib.use('Agg')
    paths = load_config()
    bench = paths.working / 'benchmarks'
    J = pd.read_csv(bench / 'benchmark_journals.csv')
    J = J[J.model == 'bipartite'].copy()
    ais_summary(J, 'bipartite')                      # adds ais_class about the RMA line
    M = pd.read_csv(bench / 'mncs_comparison_units.csv')
    M = M[(M.v > 0) & (M.mncs > 0)]

    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    # (a) AIS
    ax = axes[0, 0]
    a = J[J.ais.notna() & (J.ais > 0)]
    la = np.log10(a.ais)
    r, b, c = rma_line(la.to_numpy(), a.lv.to_numpy())
    for cls, col in CLASS_COL.items():
        x = a[a.ais_class == cls]
        ax.scatter(np.log10(x.ais), x.lv, s=6, color=col, alpha=0.6, lw=0,
                   label=f'{cls} ({len(x)})')
    xx = np.array([la.min(), la.max()])
    ax.plot(xx, c + b * xx, 'k-', lw=1)
    ax.set_xlabel(r'$\log$ AIS', fontsize=9)
    ax.set_ylabel(r'$\log v$', fontsize=9)
    ax.set_title(f'(a) Journals: AIS (r = {r:.2f}, slope {b:.2f})', fontsize=9)
    ax.legend(fontsize=7, loc='lower right', markerscale=2, title='about the line',
              title_fontsize=7)
    # (b), (c) MNCS coloured by citer standing
    lim = np.nanpercentile(np.abs(M.citer_standing), 98)
    for ax, u, lab in [(axes[0, 1], 'S', 'Journals'), (axes[1, 0], 'U', 'Institutions')]:
        x = M[M.unit_type == u]
        lm, lv = np.log10(x.mncs), np.log10(x.v)
        r, b, c = rma_line(lm.to_numpy(), lv.to_numpy())
        sc = ax.scatter(lm, lv, c=x.citer_standing, cmap='coolwarm', vmin=-lim, vmax=lim,
                        s=6, lw=0, alpha=0.8)
        xx = np.array([lm.min(), lm.max()])
        ax.plot(xx, xx, color='0.5', lw=0.8, ls='--')
        ax.plot(xx, c + b * xx, 'k-', lw=1)
        ax.set_xlabel(r'$\log$ MNCS', fontsize=9)
        ax.set_ylabel(r'$\log v$', fontsize=9)
        ax.set_title(f'({"b" if u == "S" else "c"}) {lab}: MNCS (r = {r:.2f}, slope {b:.2f})',
                     fontsize=9)
    cb = fig.colorbar(sc, cax=fig.add_axes([0.89, 0.3, 0.015, 0.4]))   # panels (b) and (c)
    cb.set_label('citer standing', fontsize=8)
    cb.ax.tick_params(labelsize=7)
    # (d) Delta vs citer standing
    ax = axes[1, 1]
    for u, col, lab in [('S', 'tab:orange', 'journals'), ('U', 'tab:blue', 'institutions')]:
        x = M[M.unit_type == u]
        rr = np.corrcoef(x.citer_standing, x.delta)[0, 1]
        ax.scatter(x.citer_standing, x.delta, s=5, color=col, alpha=0.45, lw=0,
                   label=f'{lab} (r = {rr:.2f})')
    ax.axhline(0, color='0.5', lw=0.8)
    ax.axvline(0, color='0.5', lw=0.8)
    ax.set_xlabel('citer standing', fontsize=9)
    ax.set_ylabel(r'$\Delta = \log v - \log$ MNCS', fontsize=9)
    ax.set_title(r'(d) Gap to MNCS and citer standing', fontsize=9)
    ax.legend(fontsize=7, markerscale=2)
    for ax in axes.ravel():
        ax.tick_params(labelsize=7)
        ax.grid(lw=0.3, alpha=0.5)
    fig.subplots_adjust(left=0.08, right=0.86, top=0.95, bottom=0.07, wspace=0.28, hspace=0.3)
    out = paths.plots / 'fig_indicators_latex.pdf'
    fig.savefig(out, bbox_inches='tight')
    print('written', out)


if __name__ == '__main__':
    main()
