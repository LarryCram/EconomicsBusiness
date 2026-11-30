"""Tests for run_rankings.py pure functions."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pytest

from run_rankings import RunParams, table_name, _dense_rank_desc, runs_from_csv


# ─── table_name ───────────────────────────────────────────────────────────────

def test_table_name_baseline():
    p = RunParams(run_code='20242024', fx='EBAX', tau_u=20, tau_s=20,
                  rho=0, m=(0,1,1,0), chi=0.5, alpha=1.0, label='baseline')
    assert table_name(p) == 'rk_20242024_EBAX_tauU20_tauS20_vartau_rho0_m0110_chi50_alpha100'


def test_table_name_chi_star():
    p = RunParams(run_code='20242024', fx='EBAX', tau_u=20, tau_s=20,
                  rho=0, m=(1,1,1,1), chi=-1.0, alpha=1.0, label='full-joint-chi-star')
    assert table_name(p) == 'rk_20242024_EBAX_tauU20_tauS20_vartau_rho0_m1111_chiSTAR_alpha100'


def test_table_name_time_series():
    p = RunParams(run_code='00040004', fx='EBAX', tau_u=20, tau_s=20,
                  rho=0, m=(0,1,1,0), chi=0.5, alpha=1.0, label='t1')
    assert table_name(p) == 'rk_00040004_EBAX_tauU20_tauS20_vartau_rho0_m0110_chi50_alpha100'


def test_table_name_tau40():
    p = RunParams(run_code='20242024', fx='EBAX', tau_u=40, tau_s=40,
                  rho=0, m=(0,1,1,0), chi=0.5, alpha=1.0, label='tau40')
    assert table_name(p) == 'rk_20242024_EBAX_tauU40_tauS40_vartau_rho0_m0110_chi50_alpha100'


def test_table_name_rho1():
    p = RunParams(run_code='20242024', fx='EBAX', tau_u=20, tau_s=20,
                  rho=1, m=(0,1,1,0), chi=0.5, alpha=1.0, label='rho1')
    assert table_name(p) == 'rk_20242024_EBAX_tauU20_tauS20_vartau_rho1_m0110_chi50_alpha100'


def test_table_name_fixtau():
    p = RunParams(run_code='00040004', fx='EBAX', tau_u=20, tau_s=20,
                  rho=0, m=(0,1,1,0), chi=0.5, alpha=1.0, label='t1-fix',
                  ref_units='20242024_EBAX_tauU20_tauS20')
    assert table_name(p) == 'rk_00040004_EBAX_tauU20_tauS20_fixtau_rho0_m0110_chi50_alpha100'


def test_table_name_eps1():
    p = RunParams(run_code='20242024', fx='EBAX', tau_u=20, tau_s=20,
                  rho=0, m=(0,1,1,0), chi=0.5, alpha=1.0, label='baseline-eps',
                  epsilon=1)
    assert table_name(p) == 'rk_20242024_EBAX_tauU20_tauS20_vartau_rho0_m0110_chi50_alpha100_eps1'


# ─── _dense_rank_desc ─────────────────────────────────────────────────────────

def test_dense_rank_desc_basic():
    ranks = _dense_rank_desc(np.array([3.0, 1.0, 2.0]))
    assert list(ranks) == [1, 3, 2]


def test_dense_rank_desc_ties():
    ranks = _dense_rank_desc(np.array([2.0, 2.0, 1.0]))
    assert ranks[0] == 1
    assert ranks[1] == 1
    assert ranks[2] == 2   # dense: no gap after tie


def test_dense_rank_desc_all_equal():
    ranks = _dense_rank_desc(np.array([5.0, 5.0, 5.0]))
    assert list(ranks) == [1, 1, 1]


def test_dense_rank_desc_single():
    ranks = _dense_rank_desc(np.array([42.0]))
    assert list(ranks) == [1]


# ─── runs_from_csv ────────────────────────────────────────────────────────────

def test_runs_from_csv_total_count():
    runs = runs_from_csv()
    assert len(runs) == 39


def test_runs_from_csv_time_series_labels():
    runs = runs_from_csv()
    labels = [p.label for p in runs]
    assert set(labels) >= {'t1', 't2', 't3', 't4'}
    assert 'baseline' in labels


def test_runs_from_csv_fixtau_labels():
    runs = runs_from_csv()
    labels = {p.label for p in runs}
    assert {'t1-fix', 't2-fix', 't3-fix', 't4-fix'} <= labels


def test_runs_from_csv_m_is_tuple():
    runs = runs_from_csv()
    assert all(isinstance(p.m, tuple) for p in runs)
    baseline = next(p for p in runs if p.label == 'baseline')
    assert baseline.m == (0, 1, 1, 0)


def test_runs_from_csv_chi_star():
    runs = runs_from_csv()
    chi_star = [p for p in runs if p.chi == -1.0]
    assert len(chi_star) == 1
    assert chi_star[0].label == 'full-joint-chi-star'


def test_runs_from_csv_baseline_eps():
    runs = runs_from_csv()
    eps_runs = [p for p in runs if p.epsilon == 1]
    assert len(eps_runs) == 1
    assert eps_runs[0].label == 'baseline-eps'


def test_runs_from_csv_epsilon_zero_for_others():
    runs = runs_from_csv()
    for p in runs:
        if p.label != 'baseline-eps':
            assert p.epsilon == 0, f'{p.label} has unexpected epsilon={p.epsilon}'


def test_runs_from_csv_sigma():
    runs = runs_from_csv()
    sig = {p.label for p in runs if p.sigma == 1}
    assert sig == {'baseline-sigma1', 'SS-only-sigma1', 'alpha85_uniform-sigma1'}


def test_table_name_sigma_suffix():
    runs = {p.label: p for p in runs_from_csv()}
    assert table_name(runs['baseline-sigma1']) == table_name(runs['baseline']) + '_sigma1'
    assert not table_name(runs['baseline']).endswith('_sigma1')


def test_runs_from_csv_run_code_format():
    runs = runs_from_csv()
    for p in runs:
        assert len(p.run_code) == 8
        assert p.run_code.isdigit()


def test_runs_from_csv_fixtau_have_ref_units():
    runs = runs_from_csv()
    for p in runs:
        if p.label.endswith('-fix'):
            assert p.ref_units, f'{p.label} has empty ref_units'
        else:
            assert not p.ref_units, f'{p.label} has unexpected ref_units'
