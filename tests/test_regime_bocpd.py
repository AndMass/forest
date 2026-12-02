import math
from dataclasses import replace

import numpy as np
import pytest

from forest.regime.bocpd import BocpdParams, bocpd

PARAMS = BocpdParams(
    expected_run_days=50.0,
    max_run_length=1000,
    prior_mean=0.0,
    prior_kappa=1.0,
    prior_alpha=2.0,
    prior_daily_vol=0.01,
    recent_days=5,
)


def _t_logpdf(x, mu, kappa, alpha, beta):
    nu = 2 * alpha
    scale2 = beta * (kappa + 1) / (alpha * kappa)
    return (
        math.lgamma(alpha + 0.5)
        - math.lgamma(alpha)
        - 0.5 * math.log(nu * math.pi * scale2)
        - (alpha + 0.5) * math.log1p((x - mu) ** 2 / (nu * scale2))
    )


def _update(par, x):
    mu, kappa, alpha, beta = par
    return (
        (kappa * mu + x) / (kappa + 1),
        kappa + 1,
        alpha + 0.5,
        beta + kappa * (x - mu) ** 2 / (2 * (kappa + 1)),
    )


def reference(x, p: BocpdParams):
    """Textbook BOCPD with plain Python lists, no truncation."""
    h = p.hazard
    prior = (p.prior_mean, p.prior_kappa, p.prior_alpha, p.prior_beta)
    probs, params, rows = [], [], []
    for xt in x:
        if probs:
            growth = [
                r * math.exp(_t_logpdf(xt, *par)) * (1 - h)
                for r, par in zip(probs, params, strict=True)
            ]
            new = [h * math.exp(_t_logpdf(xt, *prior))] + growth
        else:
            new = [1.0]
        z = sum(new)
        probs = [v / z for v in new]
        params = [_update(prior, xt)] + [_update(par, xt) for par in params]
        rows.append(
            (
                sum(r * par[0] for r, par in zip(probs, params, strict=True)),
                math.sqrt(
                    sum(r * par[3] / (par[2] - 1) for r, par in zip(probs, params, strict=True))
                ),
                sum(r * (k + 1) for k, r in enumerate(probs)),
                sum(probs[: p.recent_days]),
                probs[0],
            )
        )
    return np.array(rows)


def two_regimes(seed=0, n1=120, n2=80, vol1=0.01, vol2=0.04, mean2=0.0):
    rng = np.random.default_rng(seed)
    return np.r_[rng.normal(0.0, vol1, n1), rng.normal(mean2, vol2, n2)]


def as_table(res):
    return np.column_stack(
        [res.regime_mean, res.regime_vol, res.expected_run, res.p_recent, res.p_new]
    )


def test_matches_the_textbook_recursion():
    x = two_regimes()
    np.testing.assert_allclose(as_table(bocpd(x, PARAMS)), reference(x, PARAMS), rtol=1e-9)


def test_truncation_changes_nothing_before_the_cap():
    x = two_regimes()
    cap = 30
    short = as_table(bocpd(x, replace(PARAMS, max_run_length=cap)))
    full = reference(x, PARAMS)
    np.testing.assert_allclose(short[: cap - 1], full[: cap - 1], rtol=1e-9)
    assert np.isfinite(short).all()
    assert (short[:, 3] >= 0).all() and (short[:, 3] <= 1 + 1e-12).all()
    assert (short[:, 2] <= cap + 1e-9).all()


def test_no_lookahead():
    x = two_regimes(seed=3)
    full = as_table(bocpd(x, replace(PARAMS, max_run_length=40)))
    for k in (1, 2, 39, 41, 119, 121, 150):
        cut = as_table(bocpd(x[:k], replace(PARAMS, max_run_length=40)))
        np.testing.assert_array_equal(cut, full[:k])


def test_many_series_match_one_at_a_time():
    rng = np.random.default_rng(5)
    x = rng.normal(0, 0.02, (90, 4))
    x[:10, 1] = np.nan  # starts later
    x[[30, 31, 60], 2] = np.nan  # gaps
    x[:, 3] = np.nan  # never observed
    p = replace(PARAMS, max_run_length=25)
    many = bocpd(x, p)
    for j in range(3):
        col = x[:, j]
        seen = np.isfinite(col)
        one = bocpd(col[seen], p)
        for name in ("regime_mean", "regime_vol", "expected_run", "p_recent", "p_new"):
            series = getattr(many, name)[:, j]
            np.testing.assert_allclose(series[seen], getattr(one, name), rtol=1e-12)
            # a day without a return repeats the previous day's state
            for t in np.flatnonzero(~seen):
                if t > 0 and seen[:t].any():
                    assert series[t] == series[t - 1]
                else:
                    assert np.isnan(series[t])
    assert np.isnan(many.regime_vol[:, 3]).all()


def test_detects_a_volatility_jump():
    x = two_regimes(n1=300, n2=120, vol1=0.01, vol2=0.04)
    res = bocpd(x, replace(PARAMS, expected_run_days=250, recent_days=20))
    assert res.regime_vol[290] == pytest.approx(0.01, rel=0.25)
    assert res.p_recent[310] > 0.9  # within 10 days the new regime is found
    assert res.expected_run[310] < 20
    assert res.regime_vol[400] == pytest.approx(0.04, rel=0.25)
    assert res.expected_run[400] == pytest.approx(101, abs=10)


def test_detects_a_drop_in_the_mean():
    x = two_regimes(n1=300, n2=100, vol1=0.005, vol2=0.005, mean2=-0.01)
    res = bocpd(x, replace(PARAMS, expected_run_days=250))
    assert abs(res.regime_mean[290]) < 0.002
    assert res.regime_mean[350] == pytest.approx(-0.01, abs=0.002)


@pytest.mark.parametrize(
    "change",
    [
        {"expected_run_days": 1.0},
        {"max_run_length": 1},
        {"prior_alpha": 1.0},
        {"prior_kappa": 0.0},
        {"prior_daily_vol": 0.0},
        {"recent_days": 0},
    ],
)
def test_invalid_parameters_are_rejected(change):
    with pytest.raises(ValueError):
        bocpd(np.zeros(5), replace(PARAMS, **change))
