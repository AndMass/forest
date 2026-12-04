import json
from dataclasses import fields, replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("pytorch_forecasting")

from forest.backtest.folds import Fold  # noqa: E402
from forest.backtest.forecasters import check_no_lookahead, fold_key  # noqa: E402
from forest.backtest.panel import Panel  # noqa: E402
from forest.config import TFTConfig, load_config  # noqa: E402
from forest.models.tft import TFTForecaster  # noqa: E402


@pytest.fixture
def params():
    """A tiny network and a few short epochs: seconds on a CPU."""
    tft = load_config().models.tft
    return replace(
        tft,
        lookback_days=10,
        hidden_size=8,
        attention_heads=1,
        hidden_continuous_size=4,
        batch_size=64,
        batches_per_epoch=10,
        max_epochs=3,
        patience=2,
        num_workers=0,
    )


@pytest.fixture
def panel():
    """Returns that partly reverse the day after: something a network can learn."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", "2022-12-30")
    noise = rng.normal(0, 0.01, (len(dates), 6))
    r = np.zeros_like(noise)
    for t in range(1, len(dates)):
        r[t] = -0.5 * r[t - 1] + noise[t]
    adj = pd.DataFrame(10 * np.exp(r.cumsum(0)), index=dates, columns=[f"S{i}" for i in range(6)])
    adj.iloc[100:110, 2] = np.nan  # a suspension
    zeros = pd.DataFrame(0.0, index=dates, columns=adj.columns)
    return Panel(open=adj, close=adj, adj_close=adj, dividends=zeros, tradable=adj.notna())


@pytest.fixture
def fold(panel):
    d = panel.dates
    t0 = d.searchsorted(pd.Timestamp("2022-01-01"))
    v0 = d.searchsorted(pd.Timestamp("2021-01-01"))
    return Fold("expanding", 2022, d[0], d[v0 - 6], d[v0], d[t0 - 6], d[t0], d[-1], d[t0 - 1])


def fitted(params, panel, fold, horizon=1, network_dir=None):
    model = TFTForecaster(params, pred_len=5, device="cpu", seed=42, network_dir=network_dir)
    model.fit(panel.until(fold.fit_until), fold, horizon)
    return model


def test_fit_and_predict_prices(params, panel, fold):
    model = fitted(params, panel, fold)
    log = model.training_log
    assert log["train_samples"] > 0 and log["val_samples"] > 0
    assert 1 <= log["epochs"] <= params.max_epochs
    assert 1 <= log["best_epoch"] <= log["epochs"]
    test = panel.dates[panel.dates >= fold.test_start]
    for h in (1, 5):
        pred = model.predict(panel, test, h)
        assert pred.index.equals(test) and list(pred.columns) == list(panel.tickers)
        assert pred.notna().all().all()
        ratio = (pred / panel.adj_close.loc[test]).to_numpy()
        assert np.all((ratio > 0.8) & (ratio < 1.2))  # a move of a few days, not a level


def test_learns_the_reversal(params, panel, fold):
    params = replace(params, max_epochs=15, patience=15, batches_per_epoch=30, learning_rate=0.01)
    model = fitted(params, panel, fold)
    test = panel.dates[panel.dates >= fold.test_start]
    pred_ret = np.log(model.predict(panel, test, 1) / panel.adj_close.loc[test])
    last_ret = np.log(panel.adj_close / panel.adj_close.shift()).loc[test]
    corr = np.corrcoef(pred_ret.to_numpy().ravel(), last_ret.to_numpy().ravel())[0, 1]
    assert corr < -0.8  # predicts the opposite of the last move


def test_same_seed_same_predictions(params, panel, fold):
    test = panel.dates[panel.dates >= fold.test_start][:20]
    a = fitted(params, panel, fold).predict(panel, test, 5)
    b = fitted(params, panel, fold).predict(panel, test, 5)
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


def test_one_network_serves_both_horizons(params, panel, fold, tmp_path):
    first = fitted(params, panel, fold, horizon=1, network_dir=tmp_path)
    assert (tmp_path / f"{fold_key(fold)}.pt").exists()
    second = fitted(params, panel, fold, horizon=5, network_dir=tmp_path)
    assert second.training_log["reused_network"] is True
    assert second.training_log["best_epoch"] == first.training_log["best_epoch"]
    test = panel.dates[panel.dates >= fold.test_start][:20]
    pd.testing.assert_frame_equal(first.predict(panel, test, 5), second.predict(panel, test, 5))


def test_network_with_other_settings_is_trained_again(params, panel, fold, tmp_path):
    fitted(params, panel, fold, network_dir=tmp_path)
    other = fitted(replace(params, dropout=0.2), panel, fold, network_dir=tmp_path)
    assert "reused_network" not in other.training_log


def test_networks_saved_before_lstm_layers_stay_valid(params, panel, fold, tmp_path):
    """With one layer the saved settings are those of the networks saved before the setting
    existed: every field of the configuration but lstm_layers."""
    fitted(params, panel, fold, network_dir=tmp_path)
    log = json.loads((tmp_path / f"{fold_key(fold)}.json").read_text())
    assert set(log["params"]) == {f.name for f in fields(TFTConfig)} - {"lstm_layers"}


def test_two_lstm_layers(params, panel, fold, tmp_path):
    model = fitted(replace(params, lstm_layers=2), panel, fold, network_dir=tmp_path)
    assert model.net.lstm_encoder.num_layers == 2 and model.net.lstm_decoder.num_layers == 2
    again = fitted(replace(params, lstm_layers=2), panel, fold, horizon=5, network_dir=tmp_path)
    assert again.training_log["reused_network"] is True
    assert "reused_network" not in fitted(params, panel, fold, network_dir=tmp_path).training_log


def test_progress_after_every_epoch(params, panel, fold):
    rows = []
    model = TFTForecaster(params, pred_len=5, on_epoch=rows.append)
    model.fit(panel.until(fold.fit_until), fold, 1)
    assert [r["epoch"] for r in rows] == list(range(1, model.training_log["epochs"] + 1))
    assert {"test_year", "train_loss", "val_loss", "seconds"} <= set(rows[0])
    assert rows[0]["test_year"] == fold.test_year


def test_five_day_forecast_adds_up_the_daily_medians(params, panel, fold):
    model = fitted(params, panel, fold)
    day = panel.dates[[-30]]
    p1 = np.log(model.predict(panel, day, 1) / panel.adj_close.loc[day])
    p5 = np.log(model.predict(panel, day, 5) / panel.adj_close.loc[day])
    assert not np.allclose(p1.to_numpy(), p5.to_numpy())
    assert np.all(np.abs(p5.to_numpy()) < 5 * 0.05)


def test_horizon_longer_than_the_network_is_rejected(params, panel, fold):
    model = TFTForecaster(params, pred_len=5)
    with pytest.raises(ValueError, match="horizon"):
        model.fit(panel.until(fold.fit_until), fold, 6)


def test_walk_forward_trains_one_network_for_both_horizons(params, random_panel, tmp_path):
    from forest.backtest.evaluate import evaluate_model
    from forest.models.tft import TFTFactory

    panel, _ = random_panel
    tiny = replace(params, max_epochs=1, batches_per_epoch=3)
    factory = TFTFactory(tiny, pred_len=5, network_dir=tmp_path / "networks")
    report = evaluate_model(
        load_config(), panel, factory, "tft", ["rolling"], [1, 5], [2024], tmp_path
    )
    assert len(list((tmp_path / "networks").glob("*.pt"))) == 1
    reused = report.training.set_index("horizon")["reused_network"]
    assert pd.isna(reused.loc[1]) and bool(reused.loc[5])  # trained for h=1, reused for h=5
    assert set(report.forecasts["horizon"]) == {1, 5}
    assert report.equity.notna().all().all()
