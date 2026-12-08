import numpy as np
import pandas as pd
import pytest
import yaml

from forest.allocation.config import load_allocation
from forest.allocation.optimize import (
    RiskModel,
    markowitz,
    markowitz_targets,
    project_capped_simplex,
)
from forest.config import ConfigError
from forest.paths import CONFIG_DIR

# --- configuration --------------------------------------------------------------------


def test_project_config_is_valid():
    al = load_allocation(CONFIG_DIR / "default.yaml")
    assert al.max_weight < 1  # never a single stock


def test_commission_profiles():
    profiles = {p.name: p for p in load_allocation().commissions}
    percent, flat, tiered = profiles["percent"], profiles["flat"], profiles["tiered"]
    assert percent.fee(100, 1) == 1.5  # minimum
    assert percent.fee(5000, 7) == pytest.approx(9.5)  # 1.9 per mille
    assert percent.fee(50000, 1) == 18.0  # maximum
    assert [flat.fee(1000, n) for n in (1, 2, 80)] == [5.0, 5.0, 5.0]
    nth = [1, 2, 3, 4, 5, 6, 25, 26, 50, 51, 300]
    assert [tiered.fee(1000, n) for n in nth] == [8, 7, 6, 5, 4, 3, 3, 2, 2, 1.5, 1.5]


@pytest.mark.parametrize(
    "path, value",
    [
        (("method",), "equal"),
        (("max_weight",), 1.0),
        (("risk_aversion",), [0, 10]),
        (("shrinkage",), 1.5),
        (("min_history_days",), 300),
        (("choice_years",), [2010, 2021]),
        (("check_years",), [2021, 2024]),
        (("commissions", "tiered", "per_order_eur"), [[2, 8.0], [6, 3.0]]),
        (("commissions", "percent", "min_eur"), 20.0),
        (("calibration_bins",), 1),
    ],
)
def test_bad_values_are_rejected(tmp_path, config_dir, path, value):
    raw = yaml.safe_load((config_dir / "default.yaml").read_text(encoding="utf-8"))
    node = raw["allocation"]
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_allocation(bad)


# --- optimizer ------------------------------------------------------------------------


def projection_by_bisection(v, cap):
    lo, hi = v.min() - 1, v.max()
    for _ in range(200):
        tau = (lo + hi) / 2
        lo, hi = (tau, hi) if np.clip(v - tau, 0, cap).sum() > 1 else (lo, tau)
    return np.clip(v - (lo + hi) / 2, 0, cap)


def test_projection_on_the_capped_simplex():
    assert np.allclose(project_capped_simplex(np.array([3.0, 0, 0, 0]), 0.5), [0.5, *[1 / 6] * 3])
    rng = np.random.default_rng(1)
    for _ in range(50):
        raw, cap = rng.normal(0, 1, 12), rng.uniform(0.1, 0.9)
        for v in (raw, np.round(raw, 1)):  # also with equal values
            w = project_capped_simplex(v, cap)
            assert w.sum() == pytest.approx(1) and w.min() >= 0 and w.max() <= cap + 1e-12
            assert np.allclose(w, projection_by_bisection(v, cap), atol=1e-9)


def test_too_few_stocks_take_the_cap_and_leave_cash():
    assert np.allclose(project_capped_simplex(np.array([0.3, -1.0]), 0.5), [0.5, 0.5])
    assert np.allclose(project_capped_simplex(np.array([2.0]), 0.5), [0.5])


def test_risk_model_matches_the_explicit_matrix():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.02, (60, 5))
    risk, s = RiskModel(x, 0.3), 0.3
    cov = np.cov(x, rowvar=False)
    matrix = (1 - s) * cov + s * np.diag(np.diag(cov))
    w = rng.uniform(0, 1, 5)
    assert np.allclose(risk.times(w), matrix @ w)
    assert risk.variance(w) == pytest.approx(w @ matrix @ w)
    assert risk.largest_eigenvalue() >= np.linalg.eigvalsh(matrix).max() - 1e-15


def test_markowitz_meets_the_optimality_conditions():
    rng = np.random.default_rng(3)
    mu, cap, lam = rng.normal(0.001, 0.004, 15), 0.3, 20.0
    risk = RiskModel(rng.normal(0, 0.02, (252, 15)), 0.5)
    w = markowitz(mu, risk, lam, cap, max_iter=20000, tol=1e-13)
    grad = mu - lam * risk.times(w)
    free = (w > 1e-9) & (w < cap - 1e-9)
    level = grad[free].mean()
    assert w.sum() == pytest.approx(1) and free.any()
    assert np.allclose(grad[free], level, atol=1e-7)
    assert np.all(grad[w <= 1e-9] <= level + 1e-7)
    assert np.all(grad[w >= cap - 1e-9] >= level - 1e-7)


def test_markowitz_converges_quickly_on_correlated_stocks():
    # real stocks move together (one market factor): the plain accelerated method then
    # oscillates and used all its 1000 iterations every day, hours on 200 stocks
    rng = np.random.default_rng(6)
    n = 200
    beta = rng.uniform(0.5, 1.5, n)
    returns = rng.normal(0, 0.012, (252, 1)) * beta + rng.normal(0, 1, (252, n)) * 0.015
    mu, cap, lam = 0.0005 + 0.002 * rng.normal(0, 1, n), 0.5, 100.0
    risk = RiskModel(returns, 0.5)
    w = markowitz(mu, risk, lam, cap, max_iter=400)
    grad = mu - lam * risk.times(w)
    free = (w > 1e-9) & (w < cap - 1e-9)
    level = grad[free].mean()
    assert np.allclose(grad[free], level, atol=1e-8)
    assert np.all(grad[w <= 1e-9] <= level + 1e-8)


def test_risk_aversion_moves_from_the_best_forecasts_to_spreading():
    mu = np.array([0.010, 0.008, 0.001, 0.0])
    risk = RiskModel(np.random.default_rng(4).normal(0, 0.02, (252, 4)), 1.0)
    assert np.allclose(markowitz(mu, risk, 1e-3, 0.5), [0.5, 0.5, 0, 0], atol=1e-6)
    spread = markowitz(mu, risk, 1e6, 0.5)
    assert spread.min() > 0.2  # almost the minimum-variance weights


def make_inputs(days=320, n=6, seed=5):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=days)
    tickers = [f"T{i}.MI" for i in range(n)]
    rets = pd.DataFrame(rng.normal(0, 0.02, (days, n)), index=dates, columns=tickers)
    mu = pd.DataFrame(rng.normal(0, 0.003, (days, n)), index=dates, columns=tickers)
    tradable = pd.DataFrame(True, index=dates, columns=tickers)
    return mu, rets, tradable


def test_targets_skip_stocks_that_cannot_be_bought():
    mu, rets, tradable = make_inputs()
    rets.iloc[:200, 0] = np.nan  # too little history until late
    tradable.iloc[-10:, 1] = False
    mu.iloc[-10:, 2] = np.nan
    dates = rets.index[-30:]
    w = markowitz_targets(mu, rets, tradable, dates, 10.0, 0.5, 252, 100, 0.5)
    assert np.allclose(w.sum(axis=1), 1)
    assert (w.to_numpy() <= 0.5 + 1e-12).all()
    assert (w.iloc[-10:, 1:3] == 0).all().all()
    assert (w.iloc[:, 0] == 0).sum() < len(dates)  # bought once the history is long enough


def test_targets_never_look_ahead():
    mu, rets, tradable = make_inputs()
    dates = rets.index[-20:]
    full = markowitz_targets(mu, rets, tradable, dates, 10.0, 0.5, 252, 200, 0.5)
    cut = dates[9]
    changed = rets.copy()
    changed.loc[changed.index > cut] *= 5
    later = markowitz_targets(mu, changed, tradable, dates, 10.0, 0.5, 252, 200, 0.5)
    pd.testing.assert_frame_equal(full.loc[:cut], later.loc[:cut])
