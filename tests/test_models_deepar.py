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
    """With lstm and normal the saved settings are those of the networks saved before the
    two settings existed: every field of the configuration but these two."""
    log = json.loads(next(network_dir.glob("*.json")).read_text())
    assert set(log["params"]) == {f.name for f in fields(DeepARConfig)} - {"cell", "distribution"}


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
