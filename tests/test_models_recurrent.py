from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from forest.backtest.folds import Fold  # noqa: E402
from forest.backtest.forecasters import check_no_lookahead  # noqa: E402
from forest.backtest.panel import Panel  # noqa: E402
from forest.config import load_config  # noqa: E402
from forest.features import NAMES, feature  # noqa: E402
from forest.models import recurrent  # noqa: E402
from forest.models.recurrent import RecurrentForecaster, RecurrentNet  # noqa: E402
from forest.models.sequences import gather_windows, log_returns  # noqa: E402


@pytest.fixture(params=["lstm", "gru"])
def cell(request):
    return request.param


@pytest.fixture(params=["last", "attention"])
def readout(request):
    return request.param


@pytest.fixture
def params(cell, readout):
    base = getattr(load_config().models, cell)
    small = dict(lookback_days=10, hidden_size=8, num_layers=1, max_epochs=3, patience=2)
    return replace(base, readout=readout, **small)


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


@pytest.fixture
def full(panel):
    """The panel with every field the input features read."""
    rng = np.random.default_rng(1)
    adj = panel.adj_close
    move = pd.DataFrame(rng.normal(0, 0.005, adj.shape), index=adj.index, columns=adj.columns)
    return replace(
        panel,
        open=adj * np.exp(move),
        high=adj * np.exp(move.abs() + 0.002),
        low=adj * np.exp(-move.abs() - 0.002),
        volume=(1000 * np.exp(move * 100)).where(adj.notna()),
        market=adj.mean(axis=1),
    )


@pytest.fixture
def fe():
    """Short feature windows: the momentum of 252 days would leave no training sample."""
    return replace(load_config().features, volatility_days=5, momentum_days=20, volume_days=5)


def fitted(params, panel, fold, horizon=1, cell="lstm", network_dir=None, features=None):
    model = RecurrentForecaster(params, cell, "cpu", 42, None, (1, 5), network_dir, features)
    model.fit(panel.until(fold.fit_until), fold, horizon)
    return model


def test_fit_and_predict_prices(params, panel, fold, cell):
    model = fitted(params, panel, fold, cell=cell)
    assert isinstance(model.net.rnn, {"lstm": torch.nn.LSTM, "gru": torch.nn.GRU}[cell])
    log = model.training_log
    assert log["train_samples"] > 0 and log["val_samples"] > 0
    assert 1 <= log["epochs"] <= params.max_epochs
    test = panel.dates[panel.dates >= fold.test_start]
    pred = model.predict(panel, test, 1)
    assert pred.index.equals(test) and list(pred.columns) == list(panel.tickers)
    assert pred.notna().all().all()
    ratio = (pred / panel.adj_close.loc[test]).to_numpy()
    assert np.all((ratio > 0.8) & (ratio < 1.2))  # a daily move, not a level


def test_learns_the_return_of_the_chosen_target(params, panel, fold, cell, monkeypatch):
    """With from_open (increment 36) the network learns the return from tomorrow's open."""
    seen = []
    real = recurrent.log_targets

    def recording(history, horizon, target):
        seen.append(target)
        return real(history, horizon, target)

    monkeypatch.setattr(recurrent, "log_targets", recording)
    model = RecurrentForecaster(params, cell, "cpu", 42, target="from_open")
    model.fit(panel.until(fold.fit_until), fold, 1)
    assert seen and set(seen) == {"from_open"}


def test_learns_the_reversal(params, panel, fold, cell):
    params = replace(params, max_epochs=20, patience=20, batch_size=64)
    model = fitted(params, panel, fold, cell=cell)
    test = panel.dates[panel.dates >= fold.test_start]
    pred_ret = np.log(model.predict(panel, test, 1) / panel.adj_close.loc[test])
    last_ret = np.log(panel.adj_close / panel.adj_close.shift()).loc[test]
    corr = np.corrcoef(pred_ret.to_numpy().ravel(), last_ret.to_numpy().ravel())[0, 1]
    assert corr < -0.9  # predicts the opposite of the last move


def test_same_seed_same_predictions(params, panel, fold, cell):
    test = panel.dates[panel.dates >= fold.test_start][:20]
    a = fitted(params, panel, fold, cell=cell).predict(panel, test, 5)
    b = fitted(params, panel, fold, cell=cell).predict(panel, test, 5)
    pd.testing.assert_frame_equal(a, b)


def test_no_lookahead(params, panel, fold, cell):
    model = fitted(params, panel, fold, horizon=5, cell=cell)
    days = panel.dates[[-200, -100, -1]]
    check_no_lookahead(model, panel, days, 5, rtol=1e-5)


def test_missing_history_gives_no_prediction(params, panel, fold, cell):
    model = fitted(params, panel, fold, cell=cell)
    day = panel.dates[[112]]  # suspension ended 2 days before: window incomplete
    pred = model.predict(panel.until(day[0]), day, 1)
    assert np.isnan(pred.loc[day[0], "S2"]) and pred.loc[day[0], "S1"] > 0


def test_no_batch_larger_than_the_training_one(params, panel, fold, cell, monkeypatch):
    """Validation and prediction too: larger batches ran out of MPS memory on the Mac."""
    sizes = []
    forward = RecurrentNet.forward

    def recording(net, x):
        sizes.append(len(x))
        return forward(net, x)

    monkeypatch.setattr(RecurrentNet, "forward", recording)
    model = fitted(replace(params, batch_size=64), panel, fold, cell=cell)
    model.predict(panel, panel.dates[panel.dates >= fold.test_start], 1)
    assert max(sizes) == 64


def test_attention_adds_a_score_and_widens_the_head(cell):
    def size(net):
        return sum(p.numel() for p in net.parameters())

    last, attention = RecurrentNet(cell, 64, 2, 0.2), RecurrentNet(cell, 64, 2, 0.2, "attention")
    assert last.score is None
    assert size(attention) - size(last) == 65 + 64  # score layer 64 -> 1, head reads 128


def test_attention_weights_every_day_of_the_window(cell):
    torch.manual_seed(0)
    net = RecurrentNet(cell, 8, 1, 0.0, "attention").eval()
    x = torch.randn(4, 10, 1)
    out, _ = net.rnn(x)
    weights = torch.softmax(net.score(out), dim=1).squeeze(-1)
    assert torch.allclose(weights.sum(dim=1), torch.ones(4))
    assert (weights > 0).all()
    mean = (weights.unsqueeze(-1) * out).sum(dim=1)
    expected = net.head(torch.cat([out[:, -1], mean], dim=-1)).squeeze(-1)
    assert torch.allclose(net(x), expected)


def test_joint_network_predicts_both_horizons(params, panel, fold, cell):
    params = replace(params, joint_horizons=True, max_epochs=20, patience=20, batch_size=64)
    model = fitted(params, panel, fold, cell=cell)
    assert model.net.head.out_features == 2 and len(model.scalers) == 2
    assert model.scalers[0].y_std < model.scalers[1].y_std  # each target scaled on its own
    test = panel.dates[panel.dates >= fold.test_start]
    last_ret = np.log(panel.adj_close / panel.adj_close.shift()).loc[test].to_numpy().ravel()
    for h in (1, 5):
        pred = model.predict(panel, test, h)
        pred_ret = np.log(pred / panel.adj_close.loc[test]).to_numpy().ravel()
        assert np.corrcoef(pred_ret, last_ret)[0, 1] < -0.9  # both learn the reversal
    with pytest.raises(ValueError):
        model.predict(panel, test, 3)


def test_joint_network_is_trained_once_per_fold(params, panel, fold, cell, tmp_path):
    params = replace(params, joint_horizons=True)
    first = fitted(params, panel, fold, horizon=1, cell=cell, network_dir=tmp_path)
    assert "reused_network" not in first.training_log
    second = fitted(params, panel, fold, horizon=5, cell=cell, network_dir=tmp_path)
    assert second.training_log["reused_network"]
    assert second.training_log["best_epoch"] == first.training_log["best_epoch"]
    test = panel.dates[panel.dates >= fold.test_start][:20]
    for h in (1, 5):
        pd.testing.assert_frame_equal(first.predict(panel, test, h), second.predict(panel, test, h))


def test_joint_network_needs_the_horizons(params):
    with pytest.raises(ValueError, match="joint_horizons"):
        RecurrentForecaster(replace(params, joint_horizons=True), "lstm", "cpu")


def test_deeper_head_adds_a_hidden_layer(cell, readout):
    def size(net):
        return sum(p.numel() for p in net.parameters())

    width = 128 if readout == "attention" else 64
    linear = RecurrentNet(cell, 64, 2, 0.2, readout)
    deeper = RecurrentNet(cell, 64, 2, 0.2, readout, head_hidden=64)
    assert size(deeper) - size(linear) == width * 64 + 64 + 64 + 1 - (width + 1)
    assert [type(m) for m in deeper.head] == [
        torch.nn.Linear,
        torch.nn.ReLU,
        torch.nn.Dropout,
        torch.nn.Linear,
    ]
    assert deeper.head[2].p == 0.2


def test_deeper_head_learns_the_reversal(params, panel, fold, cell):
    params = replace(params, head_hidden=16, max_epochs=20, patience=20, batch_size=64)
    model = fitted(params, panel, fold, cell=cell)
    test = panel.dates[panel.dates >= fold.test_start]
    pred_ret = np.log(model.predict(panel, test, 1) / panel.adj_close.loc[test])
    last_ret = np.log(panel.adj_close / panel.adj_close.shift()).loc[test]
    corr = np.corrcoef(pred_ret.to_numpy().ravel(), last_ret.to_numpy().ravel())[0, 1]
    assert corr < -0.9


def test_deeper_head_is_saved_and_reloaded(params, panel, fold, cell, tmp_path):
    params = replace(params, head_hidden=16, joint_horizons=True)
    first = fitted(params, panel, fold, horizon=1, cell=cell, network_dir=tmp_path)
    second = fitted(params, panel, fold, horizon=5, cell=cell, network_dir=tmp_path)
    assert second.training_log["reused_network"]
    test = panel.dates[panel.dates >= fold.test_start][:20]
    pd.testing.assert_frame_equal(first.predict(panel, test, 5), second.predict(panel, test, 5))


def test_residual_layers_add_the_input_and_normalize(cell):
    def size(net):
        return sum(p.numel() for p in net.parameters())

    plain = RecurrentNet(cell, 64, 3, 0.2)
    residual = RecurrentNet(cell, 64, 3, 0.2, residual=True).eval()
    assert residual.rnn.num_layers == 1 and len(residual.layers) == 2
    assert size(residual) - size(plain) == 2 * 2 * 64  # same cells, plus two LayerNorms

    for layer in residual.layers:  # a silent layer: its output is zero
        torch.nn.init.zeros_(layer.weight_ih_l0)
        torch.nn.init.zeros_(layer.weight_hh_l0)
        torch.nn.init.zeros_(layer.bias_ih_l0)
        torch.nn.init.zeros_(layer.bias_hh_l0)
    x = torch.randn(4, 10, 1)
    first, _ = residual.rnn(x)
    expected = residual.head(residual.norms[1](residual.norms[0](first))[:, -1]).squeeze(-1)
    torch.testing.assert_close(residual(x), expected)


def test_residual_off_or_with_one_layer_is_the_network_of_before(cell):
    torch.manual_seed(0)
    before = RecurrentNet(cell, 8, 1, 0.2)
    torch.manual_seed(0)
    one_layer = RecurrentNet(cell, 8, 1, 0.2, residual=True)
    assert before.state_dict().keys() == one_layer.state_dict().keys()
    for key, value in before.state_dict().items():
        torch.testing.assert_close(one_layer.state_dict()[key], value)
    keys = RecurrentNet(cell, 8, 2, 0.2).state_dict()
    assert all(k.startswith(("rnn.", "head.")) for k in keys)  # saved networks still load


def test_residual_network_learns_the_reversal(params, panel, fold, cell):
    params = replace(params, num_layers=2, residual=True, max_epochs=20, patience=20, batch_size=64)
    model = fitted(params, panel, fold, cell=cell)
    test = panel.dates[panel.dates >= fold.test_start]
    pred_ret = np.log(model.predict(panel, test, 1) / panel.adj_close.loc[test])
    last_ret = np.log(panel.adj_close / panel.adj_close.shift()).loc[test]
    corr = np.corrcoef(pred_ret.to_numpy().ravel(), last_ret.to_numpy().ravel())[0, 1]
    assert corr < -0.9


def test_bidirectional_reads_the_window_both_ways(cell, readout):
    net = RecurrentNet(cell, 8, 2, 0.2, readout, bidirectional=True).eval()
    width = 4 * 8 if readout == "attention" else 2 * 8
    assert net.rnn.bidirectional and net.head.in_features == width
    x = torch.randn(4, 10, 1)
    out, _ = net.rnn(x)
    last = torch.cat([out[:, -1, :8], out[:, 0, 8:]], dim=-1)  # both complete readings
    if readout == "attention":
        weights = torch.softmax(net.score(out), dim=1)
        last = torch.cat([last, (weights * out).sum(dim=1)], dim=-1)
    torch.testing.assert_close(net(x), net.head(last).squeeze(-1))


def test_bidirectional_network_learns_the_reversal(params, panel, fold, cell):
    params = replace(
        params, num_layers=2, bidirectional=True, max_epochs=20, patience=20, batch_size=64
    )
    model = fitted(params, panel, fold, cell=cell)
    test = panel.dates[panel.dates >= fold.test_start]
    pred_ret = np.log(model.predict(panel, test, 1) / panel.adj_close.loc[test])
    last_ret = np.log(panel.adj_close / panel.adj_close.shift()).loc[test]
    corr = np.corrcoef(pred_ret.to_numpy().ravel(), last_ret.to_numpy().ravel())[0, 1]
    assert corr < -0.9


def test_bidirectional_network_is_saved_and_reloaded(params, panel, fold, cell, tmp_path):
    params = replace(params, bidirectional=True, joint_horizons=True)
    first = fitted(params, panel, fold, horizon=1, cell=cell, network_dir=tmp_path)
    second = fitted(params, panel, fold, horizon=5, cell=cell, network_dir=tmp_path)
    assert second.training_log["reused_network"]
    test = panel.dates[panel.dates >= fold.test_start][:20]
    pd.testing.assert_frame_equal(first.predict(panel, test, 5), second.predict(panel, test, 5))


@pytest.mark.parametrize("scale", ["global", "window"])
def test_input_features_are_channels_of_the_window(params, full, fold, fe, cell, scale):
    params = replace(params, features=NAMES, input_scale=scale)
    model = fitted(params, full, fold, cell=cell, features=fe)
    channels = 1 + len(NAMES) + (scale == "window")
    assert model.net.rnn.input_size == len(model.scalers[0].x_mean) == channels
    test = full.dates[full.dates >= fold.test_start]
    pred = model.predict(full, test, 1)
    assert pred.notna().all().all()
    ratio = (pred / full.adj_close.loc[test]).to_numpy()
    assert np.all((ratio > 0.8) & (ratio < 1.2))


def test_input_feature_carries_its_signal(params, fold, fe, cell):
    """Tomorrow's return follows today's move from open to close, which the returns do not
    show: only the network that reads the intraday feature can predict it."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", "2022-12-30")
    move = rng.normal(0, 0.01, (len(dates), 6))
    r = np.zeros_like(move)
    r[1:] = 0.5 * move[:-1] + rng.normal(0, 0.002, (len(dates) - 1, 6))
    close = pd.DataFrame(10 * np.exp(r.cumsum(0)), index=dates, columns=[f"S{i}" for i in range(6)])
    zeros = pd.DataFrame(0.0, index=dates, columns=close.columns)
    p = Panel(
        open=close * np.exp(-move),
        close=close,
        adj_close=close,
        dividends=zeros,
        tradable=close > 0,
    )
    test = dates >= fold.test_start

    def corr(features, split_return=False):
        trained = replace(
            params,
            features=features,
            split_return=split_return,
            max_epochs=20,
            patience=20,
            batch_size=64,
        )
        model = fitted(trained, p, fold, cell=cell, features=fe)
        pred = np.log(model.predict(p, dates[test], 1) / close.loc[test])
        return np.corrcoef(pred.to_numpy().ravel(), move[test].ravel())[0, 1]

    assert corr(("intraday",)) > 0.9
    assert corr((), split_return=True) > 0.9  # increment 39: the return split into its parts
    assert abs(corr(())) < 0.2


def test_no_lookahead_with_input_features(params, full, fold, fe, cell):
    params = replace(params, features=NAMES, input_scale="window")
    model = fitted(params, full, fold, horizon=5, cell=cell, features=fe)
    check_no_lookahead(model, full, full.dates[[-200, -100, -1]], 5, rtol=1e-5)


def test_split_return_reads_gap_and_intraday_instead_of_the_return(params, full, fold, fe, cell):
    """Increment 39: two channels in place of the return, whose sum is the return, then the
    input features."""
    params = replace(params, split_return=True, features=("relative_return",))
    model = fitted(params, full, fold, cell=cell, features=fe)
    assert model.net.rnn.input_size == len(model.scalers[0].x_mean) == 3
    gap, intraday, relative = model._channels(full)
    np.testing.assert_allclose(intraday, np.log(full.close / full.open).to_numpy())
    np.testing.assert_allclose(gap + intraday, log_returns(full.adj_close), atol=1e-12)
    np.testing.assert_allclose(relative, feature(full, "relative_return", fe).to_numpy())
    test = full.dates[full.dates >= fold.test_start]
    assert model.predict(full, test, 1).notna().all().all()


def test_no_lookahead_with_split_return(params, full, fold, fe, cell):
    params = replace(params, split_return=True, features=NAMES)
    model = fitted(params, full, fold, horizon=5, cell=cell, features=fe)
    check_no_lookahead(model, full, full.dates[[-200, -100, -1]], 5, rtol=1e-5)


def test_input_features_need_their_settings(params):
    with pytest.raises(ValueError, match="features settings"):
        RecurrentForecaster(replace(params, features=("momentum",)), "lstm", "cpu", 42)


def test_window_scale_divides_the_returns_by_their_deviation(params, panel):
    adj = panel.adj_close.copy()
    adj.iloc[200:230, 1] = adj.iloc[200, 1]  # 29 days without a move
    model = RecurrentForecaster(replace(params, input_scale="window"), "lstm", "cpu", 42)
    channels = model._channels(replace(panel, adj_close=adj))
    x, rows, cols, scale = model._windows(channels, np.ones(len(adj), bool))
    plain = gather_windows(channels[0], rows, cols, params.lookback_days)
    assert x.shape == (len(rows), params.lookback_days, 2)
    np.testing.assert_allclose(scale, plain.std(axis=1))
    np.testing.assert_allclose(x[..., 0], plain / scale[:, None])
    np.testing.assert_allclose(x[..., 1], np.repeat(np.log(scale)[:, None], 10, axis=1))
    kept = set(rows[cols == 1])
    assert kept.isdisjoint(range(210, 230)) and {209, 230} <= kept  # still windows: left out


def test_window_scale_learns_the_reversal_at_its_size(params, panel, fold, cell):
    params = replace(params, input_scale="window", max_epochs=20, patience=20, batch_size=64)
    model = fitted(params, panel, fold, cell=cell)
    test = panel.dates[panel.dates >= fold.test_start]
    pred_ret = np.log(model.predict(panel, test, 1) / panel.adj_close.loc[test])
    last_ret = np.log(panel.adj_close / panel.adj_close.shift()).loc[test]
    x, y = last_ret.to_numpy().ravel(), pred_ret.to_numpy().ravel()
    assert np.corrcoef(x, y)[0, 1] < -0.9
    assert np.polyfit(x, y, 1)[0] == pytest.approx(-0.5, abs=0.15)  # scaled back to a return
