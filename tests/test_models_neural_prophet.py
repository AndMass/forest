"""NeuralProphet forecaster on a small fake panel: a few seconds in all, no real data."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("neuralprophet")

from forest.backtest.folds import Fold  # noqa: E402
from forest.backtest.forecasters import check_no_lookahead  # noqa: E402
from forest.backtest.panel import Panel  # noqa: E402
from forest.config import load_config  # noqa: E402
from forest.models.neural_prophet import NeuralProphetForecaster  # noqa: E402


@pytest.fixture
def params():
    npc = load_config().models.neuralprophet
    return replace(npc, lookback_days=10, learning_rate=0.01, batch_size=128, max_epochs=4)


@pytest.fixture
def panel():
    """Returns that partly reverse the day after: something an AR model can learn."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", "2022-12-30")
    noise = rng.normal(0, 0.01, (len(dates), 6))
    r = np.zeros_like(noise)
    for t in range(1, len(dates)):
        r[t] = -0.5 * r[t - 1] + noise[t]
    adj = pd.DataFrame(10 * np.exp(r.cumsum(0)), index=dates, columns=[f"S{i}" for i in range(6)])
    adj.iloc[100:110, 2] = np.nan  # a suspension
    adj.iloc[:-150, 5] = np.nan  # listed during the test year: never seen in training
    zeros = pd.DataFrame(0.0, index=dates, columns=adj.columns)
    return Panel(open=adj, close=adj, adj_close=adj, dividends=zeros, tradable=adj.notna())


@pytest.fixture
def fold(panel):
    d = panel.dates
    t0 = d.searchsorted(pd.Timestamp("2022-01-01"))
    v0 = d.searchsorted(pd.Timestamp("2021-01-01"))
    return Fold("expanding", 2022, d[0], d[v0 - 6], d[v0], d[t0 - 6], d[t0], d[-1], d[t0 - 1])


def fitted(params, panel, fold, horizon=1, **kwargs):
    model = NeuralProphetForecaster(params, "cpu", seed=42, **kwargs)
    model.fit(panel.until(fold.fit_until), fold, horizon)
    return model


def test_fit_and_predict_prices(params, panel, fold):
    epochs = []
    model = fitted(params, panel, fold, on_epoch=epochs.append)
    log = model.training_log
    assert log["train_samples"] > 0 and log["val_samples"] > 0
    assert 1 <= log["epochs"] <= params.max_epochs and len(epochs) == log["epochs"]
    assert epochs[0]["test_year"] == 2022 and np.isfinite(epochs[0]["val_loss"])
    test = panel.dates[panel.dates >= fold.test_start]
    pred = model.predict(panel, test, 1)
    assert pred.index.equals(test) and list(pred.columns) == list(panel.tickers)
    ratio = (pred / panel.adj_close.loc[test]).to_numpy()
    assert np.all((ratio[:, :5] > 0.8) & (ratio[:, :5] < 1.2))  # a daily move, not a level
    # the stock listed during the test year: a forecast once it has 10 returns
    listed = panel.adj_close["S5"].first_valid_index()
    first = panel.dates[panel.dates.get_loc(listed) + 10]
    assert pred["S5"].loc[:first].iloc[:-1].isna().all() and pred["S5"].loc[first:].notna().all()


def test_learns_the_reversal(params, panel, fold):
    params = replace(params, learning_rate=0.05, max_epochs=15, patience=15)
    model = fitted(params, panel, fold)
    test = panel.dates[panel.dates >= fold.test_start]
    pred_ret = np.log(model.predict(panel, test, 1) / panel.adj_close.loc[test])
    last_ret = np.log(panel.adj_close / panel.adj_close.shift()).loc[test]
    ok = pred_ret.notna() & last_ret.notna()
    corr = np.corrcoef(pred_ret[ok].stack(), last_ret[ok].stack())[0, 1]
    assert corr < -0.9  # predicts the opposite of the last move


def test_keeps_the_best_epoch(params, panel, fold):
    params = replace(params, learning_rate=0.3, max_epochs=30, patience=3)  # a bumpy descent
    model = fitted(params, panel, fold)
    log = model.training_log
    assert log["epochs"] - log["best_epoch"] == params.patience  # stopped early
    val_losses = [row["val_loss"] for row in log["curve"]]
    assert log["best_val_loss"] == min(val_losses) < val_losses[-1]
    from forest.models.segments import training_frame
    from forest.models.sequences import log_returns

    loc = panel.dates.get_loc
    val = training_frame(
        log_returns(panel.adj_close), panel.tickers, loc(fold.val_start), loc(fold.val_end), 10, 1
    )
    kept = model.model.test(val, verbose=False)["Loss_test"].iloc[0]
    assert kept == pytest.approx(log["best_val_loss"], rel=1e-4)


def test_same_seed_same_predictions(params, panel, fold):
    test = panel.dates[panel.dates >= fold.test_start][:20]
    a = fitted(params, panel, fold, horizon=5).predict(panel, test, 5)
    b = fitted(params, panel, fold, horizon=5).predict(panel, test, 5)
    pd.testing.assert_frame_equal(a, b)


def test_no_lookahead(params, panel, fold):
    model = fitted(params, panel, fold, horizon=5)
    days = panel.dates[[-200, -100, -1]]
    check_no_lookahead(model, panel, days, 5, rtol=1e-5)


def test_missing_history_gives_no_prediction(params, panel, fold):
    model = fitted(params, panel, fold)
    day = panel.dates[[112]]  # suspension ended 2 days before: window incomplete
    pred = model.predict(panel.until(day[0]), day, 1)
    assert np.isnan(pred.loc[day[0], "S2"]) and pred.loc[day[0], "S1"] > 0


def test_wrong_horizon_is_refused(params, panel, fold):
    model = fitted(params, panel, fold, horizon=1)
    with pytest.raises(ValueError, match="horizon"):
        model.predict(panel, panel.dates[-3:], 5)


def test_writes_nothing_in_the_working_folder(params, panel, fold, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = fitted(params, panel, fold)
    model.predict(panel, panel.dates[-3:], 1)
    assert list(tmp_path.iterdir()) == []


def test_walk_forward_smoke(random_panel, tmp_path):
    """The whole chain on one fake year: training, cache, metrics and backtest."""
    from forest.backtest.evaluate import evaluate_model

    cfg = load_config()
    npc = replace(cfg.models.neuralprophet, lookback_days=10, max_epochs=2, batch_size=512)
    panel, _ = random_panel
    kwargs = dict(windows=["rolling"], horizons=[5], years=[2024], cache_root=tmp_path)
    report = evaluate_model(
        cfg, panel, lambda: NeuralProphetForecaster(npc, "cpu", 42), "neuralprophet", **kwargs
    )
    assert list(report.equity.columns) == ["neuralprophet_rolling_h5"]
    assert report.training["epochs"].iloc[0] == 2
    assert report.forecasts["mae"].iloc[0] > 0
    assert list(tmp_path.glob("h5/*.parquet"))
