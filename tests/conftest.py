from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import forest.allocation.config
import forest.config
import forest.live.config
import forest.regime.config
from forest.backtest.panel import Panel
from forest.paths import CONFIG_DIR

TEST_CONFIG = Path(__file__).parent / "config.yaml"
REAL_CONFIG = CONFIG_DIR / "default.yaml"  # only checked for validity, never computed with


def _merge(base, override):
    if isinstance(base, dict) and isinstance(override, dict):
        return {k: _merge(base.get(k), v) for k, v in override.items()} | {
            k: v for k, v in base.items() if k not in override
        }
    return override


@pytest.fixture(scope="session", autouse=True)
def config_dir(tmp_path_factory):
    """Point every config loader at tests/config.yaml, so that the tests compute with fixed
    values and configs/default.yaml can change freely. Keys missing from the test copy
    (new settings) come from default.yaml."""
    real = yaml.safe_load(REAL_CONFIG.read_text(encoding="utf-8"))
    fixed = yaml.safe_load(TEST_CONFIG.read_text(encoding="utf-8"))
    folder = tmp_path_factory.mktemp("configs")
    (folder / "default.yaml").write_text(
        yaml.safe_dump(_merge(real, fixed), allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    with pytest.MonkeyPatch.context() as mp:
        for module in (
            forest.allocation.config,
            forest.config,
            forest.live.config,
            forest.regime.config,
        ):
            mp.setattr(module, "CONFIG_DIR", folder)
        yield folder


def panel_from(
    close: dict,
    open_: dict | None = None,
    dividends: dict | None = None,
    tradable: dict | None = None,
    dates=None,
) -> Panel:
    """Small panel from per-ticker lists. Missing open = close, adj_close = close."""
    dates = (
        dates
        if dates is not None
        else pd.bdate_range("2024-01-01", periods=len(next(iter(close.values()))))
    )
    c = pd.DataFrame(close, index=dates, dtype=float)
    o = c.copy()
    for ticker, values in (open_ or {}).items():
        o[ticker] = np.asarray(values, dtype=float)
    d = pd.DataFrame(dividends or {}, index=dates, dtype=float).reindex(columns=c.columns)
    t = pd.DataFrame(tradable or {}, index=dates).reindex(columns=c.columns)
    t = t.fillna(1.0).astype(bool) if tradable is not None else c.notna()
    return Panel(open=o, close=c, adj_close=c.copy(), dividends=d.fillna(0.0), tradable=t)


@pytest.fixture
def make_panel():
    return panel_from


@pytest.fixture
def random_panel():
    """Many tickers on the full development calendar, for end-to-end runs."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2006-12-01", "2024-12-18")
    tickers = [f"T{i:02d}.MI" for i in range(15)]
    steps = rng.normal(0.0003, 0.015, size=(len(dates), len(tickers)))
    close = pd.DataFrame(20 * np.exp(np.cumsum(steps, axis=0)), index=dates, columns=tickers)
    tradable = close.notna() & (np.arange(len(dates))[:, None] >= 504)
    dividends = pd.DataFrame(0.0, index=dates, columns=tickers)
    dividends.iloc[::250, ::3] = 0.4
    panel = Panel(
        open=close * 1.001,
        close=close,
        adj_close=close.copy(),
        dividends=dividends,
        tradable=pd.DataFrame(tradable, index=dates, columns=tickers),
    )
    benchmark = pd.DataFrame(
        {"date": dates, "ticker": "FTSEMIB.MI", "close": close.mean(axis=1).to_numpy() * 1000}
    )
    return panel, benchmark


def synthetic_market(n_days: int = 320, n_tickers: int = 12, seed: int = 0):
    """MarketData for the live pipeline: prices around 20 €, open close to the previous
    close, one million shares a day, every stock tradable."""
    from forest.live.market import MarketData

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    tickers = [f"T{i:02d}.MI" for i in range(n_tickers)]
    drift = np.linspace(-0.001, 0.002, n_tickers)
    steps = drift + rng.normal(0.0, 0.01, size=(n_days, n_tickers))
    close = pd.DataFrame(20 * np.exp(np.cumsum(steps, axis=0)), index=dates, columns=tickers)
    gap = 1 + rng.normal(0.0, 0.002, size=close.shape)
    open_ = (close.shift(1) * gap).fillna(close)
    panel = Panel(
        open=open_,
        close=close,
        adj_close=close.copy(),
        dividends=pd.DataFrame(0.0, index=dates, columns=tickers),
        tradable=pd.DataFrame(True, index=dates, columns=tickers),
    )
    volume = pd.DataFrame(1_000_000.0, index=dates, columns=tickers)
    return MarketData(panel=panel, volume=volume)


@pytest.fixture
def make_market():
    return synthetic_market


@pytest.fixture
def live_setup(tmp_path):
    """Project config with a 20-day momentum and a live config writing under tmp_path."""
    from dataclasses import replace

    from forest.config import load_config
    from forest.live.config import load_live_config

    cfg = load_config()
    cfg = replace(cfg, baselines=replace(cfg.baselines, momentum_lookback_days=20))
    live = replace(load_live_config(), state_dir=tmp_path / "forest-live")
    return cfg, live


class FakeDarwin:
    """A local TCP server that answers like the trading port of Darwin, for the tests.

    `answers` maps a full command, or its first word, to the lines sent back; None sends
    nothing. Unknown commands get "ERR;N/A;1003". `greeting` is sent on connection, like
    the unsolicited status line Darwin may send. Every command received is recorded."""

    def __init__(self, answers: dict, greeting: tuple[str, ...] = ()):
        import socket
        import threading

        self.answers, self.greeting = answers, greeting
        self.received: list[str] = []
        self._server = socket.create_server(("127.0.0.1", 0))
        self.port = self._server.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            with conn, conn.makefile("rw", encoding="utf-8", newline="\n") as stream:
                for line in self.greeting:
                    stream.write(line + "\n")
                stream.flush()
                for raw in stream:
                    command = raw.strip()
                    self.received.append(command)
                    verb = command.split(maxsplit=1)[0] if command else ""
                    reply = self.answers.get(command, self.answers.get(verb, ["ERR;N/A;1003"]))
                    for line in reply or ():
                        stream.write(line + "\n")
                    stream.flush()

    def close(self) -> None:
        import socket

        try:  # wakes the thread blocked in accept(), so the port really closes
            self._server.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._server.close()
        self._thread.join(timeout=2)


@pytest.fixture
def fake_darwin():
    servers = []

    def start(answers: dict, greeting: tuple[str, ...] = ()) -> FakeDarwin:
        server = FakeDarwin(answers, greeting)
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.close()


DARWIN_ANSWERS = {  # Darwin with FLOWPOINT on: lists framed by BEGIN and END lines
    "FLOWPOINT TRUE": ["FLOWPOINT;TRUE"],
    "DARWINSTATUS": ["DARWIN_STATUS;CONN_OK;FALSE;Release 1.2.1 build 01/08/2020 14:10:00"],
    "INFOAVAILABILITY": ["AVAILABILITY;17:20:44;8500.5;9000.0;0.0;0.0;8600.0"],
    "INFOACCOUNT": ["INFOACCOUNT;17:20:26;4751123;13.19;-1;0.42"],
    "INFOSTOCKS": [
        "BEGIN STOCKLIST",
        "STOCK;A2A;10:40:58;100;0;100;1.2375;-1;-1",
        "STOCK;ENI;16:41:49;20;0;20;13.50;4",
        "STOCK;OLD;16:41:49;0;0;0;2.0;0",
        "END STOCKLIST",
    ],
    "ORDERLIST": [
        "BEGIN ORDERLIST",
        "ORDER;ENI;09:01:00;F240603BENI;ACQAZ;13.6;0.00;20;2003",
        "ORDER;A2A;09:01:00;F240603BA2A;ACQAZ;1.25;0.00;100;2000",
        "END ORDERLIST",
    ],
    "TABLELIST": ["BEGIN TABLE", "A0;PORTAFOGLIO", "A1;PRIMA", "END TABLE"],
    "TABLE A1;PRIMA": [
        "BEGIN LIST A1;PRIMA (3)",
        "A2A;A2A SpA",
        "ENI;ENI",
        "ISP;INTESA",
        "END LIST",
    ],
}


@pytest.fixture
def darwin_answers():
    return {k: list(v) for k, v in DARWIN_ANSWERS.items()}
