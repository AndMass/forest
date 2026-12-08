import copy
import json
from dataclasses import fields, replace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_forecasting")

from pytorch_forecasting import DeepAR, TimeSeriesDataSet  # noqa: E402

from forest.backtest.folds import Fold  # noqa: E402
from forest.backtest.forecasters import check_no_lookahead  # noqa: E402
from forest.backtest.panel import Panel  # noqa: E402
from forest.config import DeepARConfig, load_config  # noqa: E402
from forest.models import pf_data  # noqa: E402
from forest.models.deepar import (  # noqa: E402
    COLUMNS,
    DeepARFactory,
    DeepARForecaster,
    StudentTDistributionLoss,
    log_vol,
)

PRED_LEN = 5


def small_params():
    base = load_config().models.deepar
    return replace(
        base,
        lookback_days=10,
        hidden_size=8,
        num_layers=2,
        max_epochs=2,
        patience=1,
        batch_size=128,
        num_workers=0,
    )


@pytest.fixture(scope="module")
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
    adj.iloc[-30:, 4] = np.nan  # a stock that stops trading during the test year
    zeros = pd.DataFrame(0.0, index=dates, columns=adj.columns)
    return Panel(open=adj, close=adj, adj_close=adj, dividends=zeros, tradable=adj.notna())


@pytest.fixture(scope="module")
def fold(panel):
    d = panel.dates
    t0 = d.searchsorted(pd.Timestamp("2022-01-01"))
    v0 = d.searchsorted(pd.Timestamp("2021-01-01"))
    return Fold("expanding", 2022, d[0], d[v0 - 6], d[v0], d[t0 - 6], d[t0], d[-1], d[t0 - 1])


@pytest.fixture(scope="module")
def network_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("networks")


@pytest.fixture(scope="module")
def model(panel, fold, network_dir):
    m = DeepARForecaster(small_params(), PRED_LEN, "cpu", seed=42, network_dir=network_dir)
    m.fit(panel.until(fold.fit_until), fold, 1)
    return m


def test_fit_logs_training(model):
    log = model.training_log
    assert log["train_samples"] > 0 and log["val_samples"] > 0
    assert 1 <= log["best_epoch"] <= log["epochs"] <= 2
    assert np.isfinite(log["best_val_loss"])


@pytest.mark.parametrize("horizon", [1, 5])
def test_predicts_prices_on_every_test_day(model, panel, fold, horizon):
    test = panel.dates[panel.dates >= fold.test_start]
    pred = model.predict(panel, test, horizon)
    assert pred.index.equals(test) and list(pred.columns) == list(panel.tickers)
    known = pred.notna()
    assert known["S0"].all()
    assert not known["S4"].iloc[-30:].any()  # no price, no window, no forecast
    ratio = (pred / panel.adj_close.reindex(test)).stack()
    assert ((ratio > 0.8) & (ratio < 1.25)).all()  # a daily-return model, not a price model


def test_no_lookahead(model, panel, fold):
    test = panel.dates[panel.dates >= fold.test_start]
    check_no_lookahead(model, panel, list(test[[0, 40, 200]]), PRED_LEN)


def test_horizons_share_the_first_step(model, panel, fold):
    test = panel.dates[panel.dates >= fold.test_start][:20]
    one = model.predict(panel, test, 1)
    five = model.predict(panel, test, 5)
    assert not np.allclose(one.to_numpy(), five.to_numpy())
    with pytest.raises(ValueError):
        model.predict(panel, test, PRED_LEN + 1)


def test_from_open_target_leaves_out_the_first_day(model, panel, fold):
    """Increment 36: from tomorrow's open the forecast is the sum of days 2 to h."""
    test = panel.dates[panel.dates >= fold.test_start][:20]
    adj = panel.adj_close.loc[test]
    one = np.log(model.predict(panel, test, 1) / adj)
    five = np.log(model.predict(panel, test, 5) / adj)
    from_open = copy.copy(model)  # same network, the module's model is shared
    from_open.target = "from_open"
    later = np.log(from_open.predict(panel, test, 5) / adj)
    np.testing.assert_allclose(later.to_numpy(), (five - one).to_numpy(), atol=1e-6)


def window_batch(model, panel, fold):
    test = panel.dates[panel.dates >= fold.test_start][:30]
    rows = pf_data.prediction_frame(panel.adj_close, test, 10, PRED_LEN)
    ds = TimeSeriesDataSet.from_parameters(
        model.net.dataset_parameters,
        rows[COLUMNS],
        predict=True,
        stop_randomization=True,
        min_prediction_idx=None,
    )
    x, _ = next(iter(ds.to_dataloader(train=False, batch_size=1000)))
    return x


def test_mean_path_first_step_is_the_exact_mean(model, panel, fold):
    x = window_batch(model, panel, fold)
    net = model.net.eval()
    path = net.mean_path(x)
    assert path.shape == (len(x["encoder_lengths"]), PRED_LEN)
    with torch.no_grad():
        params = net(x)["prediction"]  # teacher forcing: (center, scale, loc, sigma)
    mean = params[..., 0] + params[..., 1] * params[..., 2]
    torch.testing.assert_close(path[:, 0], mean[:, 0])


def test_mean_path_matches_many_samples(model, panel, fold):
    x = window_batch(model, panel, fold)
    net = model.net.eval()
    torch.manual_seed(0)
    with torch.no_grad():
        samples = net(x, n_samples=20000)["prediction"]  # (windows, steps, samples)
    sigma = samples[:, 0].std(-1)
    gap = (samples[:, 0].mean(-1) - net.mean_path(x)[:, 0]).abs()
    assert (gap < 5 * sigma / np.sqrt(20000)).all()


def test_skipping_sequence_packing_changes_nothing(model, panel, fold):
    x = window_batch(model, panel, fold)
    net = model.net.eval()
    with torch.no_grad():
        fast = net.encode(x)
        packed = DeepAR.encode(net, x)  # the library's version packs the sequences
    for a, b in zip(fast, packed, strict=True):
        torch.testing.assert_close(a, b)


def test_network_is_reused_by_the_other_horizon(model, panel, fold, network_dir):
    saved = list(network_dir.glob("*.pt"))
    assert len(saved) == 1
    factory = DeepARFactory(small_params(), PRED_LEN, "cpu", 42, network_dir=network_dir)
    again = factory()
    again.fit(panel.until(fold.fit_until), fold, 5)
    assert again.training_log["reused_network"] is True
    test = panel.dates[panel.dates >= fold.test_start][:10]
    pd.testing.assert_frame_equal(again.predict(panel, test, 5), model.predict(panel, test, 5))


def test_network_with_other_settings_is_not_reused(model, panel, fold, network_dir):
    saved = next(network_dir.glob("*.pt"))
    other = DeepARForecaster(replace(small_params(), hidden_size=4), PRED_LEN, "cpu", 42)
    assert other._load(saved) is False


def test_networks_saved_before_cell_and_distribution_stay_valid(model, network_dir):
    """With lstm, normal and no features the saved settings are those of the networks saved
    before the three settings existed: every field of the configuration but these three."""
    log = json.loads(next(network_dir.glob("*.json")).read_text())
    added = {"cell", "distribution", "features"}
    assert set(log["params"]) == {f.name for f in fields(DeepARConfig)} - added


def test_student_t_loss_is_the_likelihood_of_the_scaled_t():
    raw = torch.tensor([[[0.3, -0.5, 1.2]]])  # loc, scale and df before the softplus
    target_scale = torch.tensor([[0.0, 0.02]])  # centre and volatility of the window
    x = StudentTDistributionLoss().rescale_parameters(raw, target_scale, None)
    loc, scale, df = 0.3, torch.nn.functional.softplus(torch.tensor(-0.5)), 2 + np.log1p(np.e**1.2)
    assert x[0, 0, 4].item() == pytest.approx(df, rel=1e-6)
    y = torch.tensor([[0.01]])
    t = torch.distributions.StudentT(torch.tensor(df), loc, scale)
    expected = -(t.log_prob(y / 0.02) - np.log(0.02))
    torch.testing.assert_close(StudentTDistributionLoss().loss(x, y), expected.float())


@pytest.fixture(scope="module")
def student_gru(panel, fold, tmp_path_factory):
    params = replace(small_params(), cell="gru", distribution="student_t")
    folder = tmp_path_factory.mktemp("student")
    m = DeepARForecaster(params, PRED_LEN, "cpu", seed=42, network_dir=folder)
    m.fit(panel.until(fold.fit_until), fold, 1)
    return m, folder


def test_student_t_and_gru_networks(student_gru, panel, fold):
    model, folder = student_gru
    assert isinstance(model.net.rnn, torch.nn.GRU)
    assert isinstance(model.net.loss, StudentTDistributionLoss)
    x = window_batch(model, panel, fold)
    net = model.net.eval()
    with torch.no_grad():
        params = net(x)["prediction"]  # (center, scale, loc, sigma, df)
    assert (params[..., 4] > 2).all()
    mean = params[..., 0] + params[..., 1] * params[..., 2]
    torch.testing.assert_close(net.mean_path(x)[:, 0], mean[:, 0])
    test = panel.dates[panel.dates >= fold.test_start][:10]
    assert model.predict(panel, test, 5).notna().any().any()

    saved = next(folder.glob("*.pt"))
    assert json.loads(saved.with_suffix(".json").read_text())["params"]["distribution"] == (
        "student_t"
    )
    again = DeepARForecaster(model.params, PRED_LEN, "cpu", 42)
    assert again._load(saved) is True
    pd.testing.assert_frame_equal(again.predict(panel, test, 5), model.predict(panel, test, 5))
    normal = replace(model.params, distribution="normal")
    assert DeepARForecaster(normal, PRED_LEN, "cpu", 42)._load(saved) is False


def test_same_seed_same_network(panel, fold):
    preds = []
    for _ in range(2):
        m = DeepARForecaster(replace(small_params(), max_epochs=1), PRED_LEN, "cpu", seed=7)
        m.fit(panel.until(fold.fit_until), fold, 1)
        preds.append(m.predict(panel, panel.dates[-5:], 1))
    pd.testing.assert_frame_equal(preds[0], preds[1])


def test_windows_scaled_by_their_own_volatility():
    """Stocks that fall: the per-series scale that pytorch-forecasting warns about (the mean
    return, below 1e-7) is never used. Each window is divided by the std of its own returns."""
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2020-01-01", periods=300)
    r = rng.normal(-0.003, 0.02, (len(dates), 2))  # about -0.3% a day
    adj = pd.DataFrame(10 * np.exp(r.cumsum(0)), index=dates, columns=["A", "B"])
    params = small_params()
    L = params.lookback_days
    frame = pf_data.long_frame(adj, L)
    assert (frame.groupby("group")["log_ret"].mean() < -1e-3).all()  # the case that warns
    ds = DeepARForecaster(params, PRED_LEN).dataset(frame, int(frame["time_idx"].min()))
    i_ret, i_vol = ds.reals.index("log_ret"), ds.reals.index("log_ret_scale")
    for k in range(0, len(ds), 50):
        x, _ = ds[k]
        row = ds.index.iloc[k]
        raw = ds.data["target"][0][row.index_start : row.index_end + 1]
        std = raw[:L].std() + torch.finfo(torch.float32).eps
        torch.testing.assert_close(x["x_cont"][:, i_ret], raw / std)
        assert x["x_cont"][0, i_vol].item() == pytest.approx(log_vol(std.item()), rel=1e-5)
        assert x["target_scale"][1] == pytest.approx(std.item(), rel=1e-5)


# -- input features (increment 34) ---------------------------------------------------------


@pytest.fixture(scope="module")
def fe():
    """Short feature windows, as for LSTM and GRU."""
    return replace(load_config().features, volatility_days=5, momentum_days=20, volume_days=5)


@pytest.fixture(scope="module")
def intraday_panel():
    """Tomorrow's return follows today's move from open to close, which the returns do not
    show."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", "2022-12-30")
    move = rng.normal(0, 0.01, (len(dates), 6))
    r = np.zeros_like(move)
    r[1:] = 0.5 * move[:-1] + rng.normal(0, 0.002, (len(dates) - 1, 6))
    close = pd.DataFrame(10 * np.exp(r.cumsum(0)), index=dates, columns=[f"S{i}" for i in range(6)])
    zeros = pd.DataFrame(0.0, index=dates, columns=close.columns)
    return Panel(
        open=close * np.exp(-move),
        close=close,
        adj_close=close,
        dividends=zeros,
        tradable=close > 0,
    )


def fitted_with(features, panel, fold, fe):
    """Enough training to learn the signal: 15 epochs of small batches, a larger step."""
    changes = {"max_epochs": 15, "patience": 15, "batch_size": 64, "learning_rate": 0.01}
    params = replace(small_params(), features=features, **changes)
    m = DeepARForecaster(params, PRED_LEN, "cpu", seed=42, features=fe)
    m.fit(panel.until(fold.fit_until), fold, 1)
    return m


@pytest.fixture(scope="module")
def intraday_model(intraday_panel, fold, fe):
    return fitted_with(("intraday", "relative_return"), intraday_panel, fold, fe)


def test_input_feature_carries_its_signal(intraday_model, intraday_panel, fold, fe):
    """Only the network that reads the intraday feature can predict tomorrow: the feature of
    day t reaches the forecast even if the forecast days get it as zero."""
    close = intraday_panel.close
    test = intraday_panel.dates[intraday_panel.dates >= fold.test_start]
    move = np.log(close / intraday_panel.open).loc[test].to_numpy().ravel()

    def corr(model):
        pred = np.log(model.predict(intraday_panel, test, 1) / close.loc[test])
        return np.corrcoef(pred.to_numpy().ravel(), move)[0, 1]

    assert corr(intraday_model) > 0.9
    plain = fitted_with((), intraday_panel, fold, fe)
    assert abs(corr(plain)) < 0.2


def feature_batch(model, panel, fold, fe):
    test = panel.dates[panel.dates >= fold.test_start][:30]
    rows = pf_data.prediction_frame(
        panel.adj_close, test, 10, PRED_LEN, model.feature_tables(panel)
    )
    ds = TimeSeriesDataSet.from_parameters(
        model.net.dataset_parameters,
        rows[model.columns],
        predict=True,
        stop_randomization=True,
        min_prediction_idx=None,
    )
    x, _ = next(iter(ds.to_dataloader(train=False, batch_size=1000)))
    return x


def test_forecast_days_never_read_the_features(intraday_model, intraday_panel, fold, fe):
    """In training as in prediction: whatever the features of the forecast days, the output
    does not change; the features of the window do change it."""
    net = intraday_model.net.eval()
    x = feature_batch(intraday_model, intraday_panel, fold, fe)
    where = [net.hparams.x_reals.index(n) for n in ("intraday", "relative_return")]
    noisy = {k: v.clone() for k, v in x.items() if torch.is_tensor(v)}
    noisy = {**x, **noisy}
    noisy["decoder_cont"][..., where] = torch.randn_like(noisy["decoder_cont"][..., where])
    with torch.no_grad():
        torch.testing.assert_close(net(noisy)["prediction"], net(x)["prediction"])
        torch.testing.assert_close(net.mean_path(noisy), net.mean_path(x))
        noisy["encoder_cont"][..., where] += 1.0
        assert not torch.allclose(net.mean_path(noisy), net.mean_path(x))


def test_no_lookahead_with_input_features(intraday_model, intraday_panel, fold):
    test = intraday_panel.dates[intraday_panel.dates >= fold.test_start]
    check_no_lookahead(intraday_model, intraday_panel, list(test[[0, 40, 200]]), PRED_LEN)


def test_network_with_features_is_saved_and_reused(intraday_panel, fold, fe, tmp_path):
    params = replace(small_params(), features=("intraday",), max_epochs=1)
    first = DeepARForecaster(params, PRED_LEN, "cpu", 42, network_dir=tmp_path, features=fe)
    first.fit(intraday_panel.until(fold.fit_until), fold, 1)
    log = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert log["params"]["features"] == ["intraday"] and "feature_windows" in log["params"]
    again = DeepARForecaster(params, PRED_LEN, "cpu", 42, network_dir=tmp_path, features=fe)
    again.fit(intraday_panel.until(fold.fit_until), fold, 5)
    assert again.training_log["reused_network"] is True
    test = intraday_panel.dates[intraday_panel.dates >= fold.test_start][:10]
    pd.testing.assert_frame_equal(
        again.predict(intraday_panel, test, 5), first.predict(intraday_panel, test, 5)
    )
    plain = DeepARForecaster(replace(params, features=()), PRED_LEN, "cpu", 42, features=fe)
    assert plain._load(next(tmp_path.glob("*.pt"))) is False


def test_input_features_need_their_settings():
    with pytest.raises(ValueError, match="features settings"):
        DeepARForecaster(replace(small_params(), features=("momentum",)), PRED_LEN)
