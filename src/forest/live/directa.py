"""Directa as a broker of the pipeline, through Darwin (increment 15: read-only).

The account seen by the pipeline is the stocks' available cash and the holdings, with
Directa codes turned into Yahoo tickers: the code is the ticker without ".MI", unless
`live.directa.ticker_overrides` says otherwise. Placing and cancelling orders arrives
with increment 16: until then both are refused.
"""

from __future__ import annotations

from collections.abc import Callable

from forest.live.broker import Account, Position
from forest.live.config import DirectaConfig
from forest.live.darwin import DarwinClient, Holding, ReadOnlyError
from forest.live.orders import Order


def to_directa(ticker: str, cfg: DirectaConfig) -> str:
    """Yahoo ticker -> Directa code."""
    if ticker in cfg.ticker_overrides:
        return cfg.ticker_overrides[ticker]
    return ticker.removesuffix(cfg.ticker_suffix)


def to_yahoo(code: str, cfg: DirectaConfig) -> str:
    """Directa code -> Yahoo ticker."""
    for ticker, override in cfg.ticker_overrides.items():
        if override == code:
            return ticker
    return f"{code}{cfg.ticker_suffix}"


def client_factory(cfg: DirectaConfig) -> Callable[[], DarwinClient]:
    def make() -> DarwinClient:
        return DarwinClient(
            cfg.host,
            cfg.trading_port,
            cfg.timeout_seconds,
            cfg.idle_seconds,
            flowpoint=cfg.flowpoint,
        )

    return make


def positions_from(holdings: list[Holding], cfg: DirectaConfig) -> dict[str, Position]:
    """Holdings with at least one share, by Yahoo ticker; cost = average price x shares."""
    out = {}
    for h in holdings:
        if h.portfolio_qty > 0:
            ticker = to_yahoo(h.ticker, cfg)
            out[ticker] = Position(ticker, h.portfolio_qty, h.avg_price * h.portfolio_qty)
    return out


class DirectaReadOnlyBroker:
    """Reads the Directa account through Darwin; refuses to place or cancel orders."""

    name = "directa"

    def __init__(self, cfg: DirectaConfig, make_client: Callable[[], DarwinClient] | None = None):
        self.cfg = cfg
        self.make_client = make_client or client_factory(cfg)

    def account(self) -> Account:
        with self.make_client() as darwin:
            cash = darwin.availability().stocks
            holdings = darwin.holdings()
        return Account(cash=cash, positions=positions_from(holdings, self.cfg))

    def open_order_ids(self) -> list[str]:
        with self.make_client() as darwin:
            return [o.order_id for o in darwin.orders() if o.is_open]

    def known_order_ids(self) -> set[str]:
        with self.make_client() as darwin:
            return {o.order_id for o in darwin.orders()}

    def place(self, order: Order) -> None:
        raise ReadOnlyError(f"{order.order_id}: gli ordini veri arrivano con l'incremento 16")

    def cancel_all(self) -> list[str]:
        raise ReadOnlyError("annullare gli ordini su Directa arriva con l'incremento 16")
