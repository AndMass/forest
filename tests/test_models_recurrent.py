from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from forest.backtest.folds import Fold  # noqa: E402
from forest.backtest.forecasters import check_no_lookahead  # noqa: E402
from forest.backtest.panel import Panel  # noqa: E402
from forest.config import load_config  # noqa: E402
from forest.models.recurrent import RecurrentForecaster, RecurrentNet  # noqa: E402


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


def fitted(params, panel, fold, horizon=1, cell="lstm"):
    model = RecurrentForecaster(params, cell, "cpu", seed=42)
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


def test_learns_the_reversal(params, panel, fold, cell):
    # The weighted mean has no notion of position: it must first learn which day matters,
    # so attention needs more epochs to find the last one.
    epochs = 20 if params.readout == "last" else 80
    params = replace(params, max_epochs=epochs, patience=epochs, batch_size=64)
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


def test_attention_adds_one_score_per_hidden_unit(cell):
    def size(net):
        return sum(p.numel() for p in net.parameters())

    last, attention = RecurrentNet(cell, 64, 2, 0.2), RecurrentNet(cell, 64, 2, 0.2, "attention")
    assert last.score is None
    assert size(attention) - size(last) == 65  # a linear layer from 64 units to 1 score


def test_attention_weights_every_day_of_the_window(cell):
    torch.manual_seed(0)
    net = RecurrentNet(cell, 8, 1, 0.0, "attention").eval()
    x = torch.randn(4, 10)
    out, _ = net.rnn(x.unsqueeze(-1))
    weights = torch.softmax(net.score(out), dim=1).squeeze(-1)
    assert torch.allclose(weights.sum(dim=1), torch.ones(4))
    assert (weights > 0).all()
    expected = net.head((weights.unsqueeze(-1) * out).sum(dim=1)).squeeze(-1)
    assert torch.allclose(net(x), expected)
