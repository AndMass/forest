from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from forest.backtest.compare import Candidate, compare_predictions
from forest.backtest.folds import make_folds
from forest.backtest.forecasters import check_no_lookahead
from forest.backtest.panel import future_price
from forest.config import load_config
from forest.models.combinations import (
    MeanCombination,
    StackingCombination,
    fit_weights,
    nnls_from_moments,
    walk_forward_combination,
)


@pytest.fixture
def cfg():
    return load_config()


def synthetic_base(panel, folds, horizon, seed=1, target="close_price"):
    """Saved forecasts of two toy models on the test years: 'good' knows the future
    return (of `target`) up to some noise and a market-wide bias, 'noise' is pure noise."""
    rng = np.random.default_rng(seed)
    adj = panel.adj_close
    dates = panel.dates[(panel.dates >= folds[0].test_start) & (panel.dates <= folds[-1].test_end)]
    actual = np.log(future_price(panel, horizon, target) / adj).reindex(dates).fillna(0.0)
    shape = actual.shape
    bias = rng.normal(0, 0.01, size=(shape[0], 1))  # same for every stock on a day
    good = 0.5 * actual + bias + rng.normal(0, 0.01, size=shape)
    noise = pd.DataFrame(rng.normal(0, 0.02, size=shape), index=dates, columns=adj.columns)
    current = adj.reindex(dates)
    return {"good": current * np.exp(good), "noise": current * np.exp(noise)}


def test_nnls_clips_orthogonal_columns():
    # orthogonal columns: the constrained optimum is the unconstrained one clipped at zero
    x = np.diag([1.0, 2.0, 3.0])
    y = np.array([2.0, -4.0, 3.0])
    w = nnls_from_moments(x.T @ x, x.T @ y)
    np.testing.assert_allclose(w, [2.0, 0.0, 1.0])


def test_nnls_satisfies_optimality_conditions():
    rng = np.random.default_rng(3)
    for _ in range(20):
        x = rng.normal(size=(200, 4))
        x[:, 1] += 0.8 * x[:, 0]  # correlated models, like two similar networks
        y = x @ rng.normal(size=4) + rng.normal(size=200)
        w = nnls_from_moments(x.T @ x, x.T @ y)
        grad = x.T @ (x @ w - y)
        assert (w >= 0).all()
        np.testing.assert_allclose(grad[w > 0], 0.0, atol=1e-8)
        assert (grad[w == 0] >= -1e-8).all()


def test_nnls_without_useful_models_gives_zero():
    x = np.array([[1.0], [2.0], [3.0]])
    assert nnls_from_moments(x.T @ x, x.T @ -x[:, 0]).tolist() == [0.0]


def test_cross_sectional_weights_ignore_market_moves():
    rng = np.random.default_rng(4)
    signal = rng.normal(size=(300, 20))
    market = rng.normal(0, 5, size=(300, 1))
    target = 2 * signal + market + rng.normal(0, 0.1, size=signal.shape)
    returns = np.stack([signal + market * 3, rng.normal(size=signal.shape)])
    universe = np.ones_like(signal, dtype=bool)
    w, rows = fit_weights(returns, target, universe, cross_sectional=True)
    assert rows == 300 * 20
    np.testing.assert_allclose(w, [2.0, 0.0], atol=0.05)


def test_fit_weights_skips_untradable_and_missing():
    returns = np.ones((2, 3, 4))
    returns[1, 0, 0] = np.nan
    target = np.ones((3, 4))
    universe = np.ones((3, 4), dtype=bool)
    universe[2, :3] = False  # a single stock left on the last day: dropped too
    _, rows = fit_weights(returns, target, universe, cross_sectional=True)
    assert rows == 3 + 4


def test_mean_is_geometric_mean_and_needs_every_model(make_panel):
    panel = make_panel({"A": [10.0, 10.0, 10.0], "B": [20.0, 20.0, 20.0]})
    dates = panel.dates
    one = pd.DataFrame({"A": [11.0, 12.0, 10.0], "B": [22.0, np.nan, 20.0]}, index=dates)
    two = pd.DataFrame({"A": [11.0, 7.5, 10.0], "B": [18.0, 20.0, 20.0]}, index=dates)
    model = MeanCombination({"one": one, "two": two})
    model.fit(panel, None, 1)
    pred = model.predict(panel, dates, 1)
    assert pred.loc[dates[0], "A"] == pytest.approx(11.0)
    assert pred.loc[dates[0], "B"] == pytest.approx(np.sqrt(22.0 * 18.0))
    assert pred.loc[dates[1], "A"] == pytest.approx(np.sqrt(12.0 * 7.5))
    assert np.isnan(pred.loc[dates[1], "B"])  # one model has no forecast


def test_stacking_learns_from_earlier_years_only(cfg, random_panel):
    panel, _ = random_panel
    window = next(w for w in cfg.backtest.windows if w.kind == "expanding")
    folds = make_folds(panel.dates, cfg.backtest, window)[:3]  # 2012-2014
    base = synthetic_base(panel, folds, 5)
    params = cfg.combinations.stacking

    first = StackingCombination(base, params, cfg.target.kind)
    first.fit(panel.until(folds[0].fit_until), folds[0], 5)
    assert first.training_log["fallback"] and first.training_log["rows"] == 0
    np.testing.assert_allclose(first.weights, [0.5, 0.5])

    fold = folds[2]
    model = StackingCombination(base, params, cfg.target.kind)
    model.fit(panel.until(fold.fit_until), fold, 5)
    log = model.training_log
    assert not log["fallback"] and log["rows"] > 0
    assert pd.Timestamp(log["first_date"]) == folds[0].test_start
    assert pd.Timestamp(log["last_date"]) == fold.val_end < fold.test_start
    assert log["w_good"] > 0.3 and log["w_noise"] < 0.05

    # what happens after the end of the validation cannot move the weights
    later = {k: v.copy() for k, v in base.items()}
    for v in later.values():
        v.loc[v.index > fold.val_end] *= 1.5
    again = StackingCombination(later, params, cfg.target.kind)
    again.fit(panel.until(fold.fit_until), fold, 5)
    np.testing.assert_array_equal(again.weights, model.weights)

    with pytest.raises(ValueError, match="before the test year"):
        again.fit(panel.until(fold.test_end), fold, 5)


def test_stacking_fits_the_configured_target(cfg, random_panel):
    """With the from_open target (increment 36) the weights go to the model that knows
    the return from tomorrow's open, with close_price to the one that knows the close."""
    panel, _ = random_panel
    gaps = np.random.default_rng(5).normal(0, 0.01, size=panel.close.shape)
    panel = replace(panel, open=panel.close.shift(1) * np.exp(gaps))  # a real overnight move
    window = next(w for w in cfg.backtest.windows if w.kind == "expanding")
    folds = make_folds(panel.dates, cfg.backtest, window)[:3]
    close = synthetic_base(panel, folds, 5, seed=1, target="close_price")["good"]
    from_open = synthetic_base(panel, folds, 5, seed=2, target="from_open")["good"]
    base = {"close": close, "open": from_open}
    for target, best in (("close_price", "w_close"), ("from_open", "w_open")):
        model = StackingCombination(base, cfg.combinations.stacking, target)
        model.fit(panel.until(folds[2].fit_until), folds[2], 5)
        weights = model.weights_log()
        assert weights[best] == max(weights.values()), (target, weights)


@pytest.mark.parametrize("method", ["mean", "stacking"])
def test_combinations_do_not_look_ahead(cfg, random_panel, method):
    panel, _ = random_panel
    window = next(w for w in cfg.backtest.windows if w.kind == "rolling")
    folds = make_folds(panel.dates, cfg.backtest, window)[:2]
    base = synthetic_base(panel, folds, 1)
    model = (
        MeanCombination(base)
        if method == "mean"
        else StackingCombination(base, cfg.combinations.stacking, cfg.target.kind)
    )
    model.fit(panel.until(folds[1].fit_until), folds[1], 1)
    days = panel.dates[(panel.dates >= folds[1].test_start)][[0, 50, 100]]
    check_no_lookahead(model, panel, days, 1)


def test_walk_forward_combination_and_regime_filter(cfg, random_panel):
    panel, _ = random_panel
    window = next(w for w in cfg.backtest.windows if w.kind == "expanding")
    folds = make_folds(panel.dates, cfg.backtest, window)[:2]  # 2012-2013
    base = synthetic_base(panel, folds, 5)
    params = cfg.combinations.stacking
    kind = cfg.target.kind
    stack, logs = walk_forward_combination("stacking", base, panel, folds, 5, params, kind)
    mean, _ = walk_forward_combination("mean", base, panel, folds, 5, params, kind)
    assert [r["test_year"] for r in logs] == [2012, 2013]
    assert logs[0]["fallback"] and not logs[1]["fallback"]
    test_dates = panel.dates[(panel.dates >= folds[0].test_start)]
    assert stack.index.equals(test_dates[test_dates <= folds[-1].test_end])
    # the first year has nothing to learn from: stacking is the mean there
    pd.testing.assert_frame_equal(stack.loc[:"2012"], mean.loc[:"2012"])

    stress_days = stack.index[(stack.index >= "2013-03-01") & (stack.index < "2013-06-01")]

    def regime_filter(scores, rebalance):
        out = scores.copy()
        out.loc[stress_days] = np.nan
        return out, rebalance.union(stress_days[:1]).union(stress_days[-1:] + pd.offsets.BDay())

    candidates = [Candidate("good", "expanding", 5, base["good"].loc[stack.index])]
    candidates += [Candidate("stacking", "expanding", 5, stack)]
    filters = {"bocpd": regime_filter}
    report = compare_predictions(cfg.backtest, kind, panel, candidates, filters)
    assert list(report.equity.columns) == [
        "good_expanding_h5",
        "good_expanding_h5_bocpd",
        "stacking_expanding_h5",
        "stacking_expanding_h5_bocpd",
    ]
    assert list(report.forecasts["model"]) == ["good", "stacking"]
    filtered = report.engine_results["stacking_expanding_h5_bocpd"].positions
    assert (filtered.loc[stress_days[1:]] == 0).all()  # out of the market the day after
    assert filtered.loc["2013-07"].gt(0).all()  # and back in once the stress is over
    plain = report.engine_results["stacking_expanding_h5"].positions
    assert plain.loc[stress_days[1:]].gt(0).all()
    # the oracle-like model ranks better than chance, and stacking keeps it
    ic = report.forecasts.set_index("model")["information_coefficient"]
    assert ic["good"] > 0.2 and ic["stacking"] > 0.2


def test_real_bocpd_filter_plugs_in(cfg, random_panel):
    """With the BOCPD module of increment 10 installed, the script's wiring works."""
    regime = pytest.importorskip("forest.regime.filter")
    from forest.regime.config import load_regime_filter

    panel, benchmark = random_panel
    rf = load_regime_filter()
    stress = regime.regime_stress(benchmark, panel, rf)
    window = next(w for w in cfg.backtest.windows if w.kind == "expanding")
    folds = make_folds(panel.dates, cfg.backtest, window)[:2]
    base = synthetic_base(panel, folds, 5)
    params, kind = cfg.combinations.stacking, cfg.target.kind
    mean, _ = walk_forward_combination("mean", base, panel, folds, 5, params, kind)

    def bocpd(scores, rebalance):
        return regime.apply_regime_filter(scores, rebalance, stress, rf, panel.tradable)

    candidates = [Candidate("mean", "expanding", 5, mean)]
    report = compare_predictions(cfg.backtest, kind, panel, candidates, {"bocpd": bocpd})
    assert list(report.equity.columns) == ["mean_expanding_h5", "mean_expanding_h5_bocpd"]
