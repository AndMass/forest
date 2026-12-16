"""Load and validate the project configuration (configs/default.yaml)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from forest.paths import CONFIG_DIR

KNOWN_MODELS = {"lstm", "gru", "tft", "deepar", "neuralprophet"}
KNOWN_COMBINATIONS = {"mean", "stacking", "bocpd_filter"}
KNOWN_MEAN = {"equal_log_returns"}
KNOWN_META_MODELS = {"nnls"}
KNOWN_STACKING_TARGETS = {"cross_sectional", "raw"}
KNOWN_STACKING_UNIVERSES = {"tradable"}
KNOWN_STACKING_HISTORY = {"previous_test_years"}
KNOWN_STACKING_FALLBACK = {"mean"}
KNOWN_WINDOWS = {"expanding", "rolling"}
KNOWN_TARGETS = {"close_price", "from_open"}
KNOWN_REBALANCE = {"every_horizon"}
KNOWN_EXECUTION = {"next_open"}
KNOWN_SIZING = {"equal_entry"}
KNOWN_PRICES = {"real_close_cash_dividends"}
KNOWN_BENCHMARK = {"buy_and_hold"}
KNOWN_EW_REBALANCE = {"monthly"}
KNOWN_FORECAST_BASELINES = {"random_walk"}
KNOWN_LOSSES = {"huber", "mse"}
KNOWN_DEVICES = {"auto", "mps", "cuda", "cpu"}
RECURRENT_MODELS = ("lstm", "gru")
KNOWN_TUNING_METHODS = {"optuna_tpe"}
KNOWN_TUNING_OBJECTIVES = {"information_coefficient"}
TUNABLE_MODELS = (*RECURRENT_MODELS, "neuralprophet", "deepar", "tft")
KNOWN_READOUTS = {"last", "attention"}
KNOWN_DEEPAR_CELLS = {"lstm", "gru"}
KNOWN_DISTRIBUTIONS = {"normal", "student_t"}
KNOWN_INPUT_SCALES = {"global", "window"}
# Architecture variants of LSTM and GRU (increments 20-22) and the value that switches them off,
# then the DeepAR and TFT settings added for the tuning, with the value they had before
# (increment 19), then the input features of LSTM and GRU (increment 29), NeuralProphet
# (increment 33), DeepAR (increment 34) and TFT (increment 35), and the daily return of LSTM
# and GRU split into night and day (increment 39).
# Switched off they are left out of result_settings, so the results cached and the tuning
# studies started before a variant existed stay valid.
VARIANTS_OFF = {
    "readout": "last",
    "joint_horizons": False,
    "head_hidden": 0,
    "residual": False,
    "bidirectional": False,
    "cell": "lstm",
    "distribution": "normal",
    "lstm_layers": 1,
    "features": (),
    "input_scale": "global",
    "split_return": False,
}


class ConfigError(ValueError):
    """Raised when the configuration is inconsistent."""


@dataclass(frozen=True)
class DataConfig:
    source: str
    market: str
    listed_only: bool
    start: date
    end: date | None
    min_median_turnover_eur: float
    price_column: str
    benchmark: str
    etfs: tuple[str, ...] = ()  # Yahoo tickers of ETFs downloaded next to the stocks


@dataclass(frozen=True)
class HoldoutConfig:
    start: date
    gap_days: int
    unseal_env: str


@dataclass(frozen=True)
class CleaningConfig:
    jump_threshold: float
    spike_revert_days: int
    spike_revert_tolerance: float
    split_ratio_min: float
    suspension_min_days: int
    review_top_jumps: int


@dataclass(frozen=True)
class EligibilityConfig:
    liquidity_window_days: int
    min_history_days: int


@dataclass(frozen=True)
class TargetConfig:
    kind: str
    horizons_days: tuple[int, ...]

    @property
    def max_horizon(self) -> int:
        return max(self.horizons_days)


@dataclass(frozen=True)
class RecurrentConfig:
    lookback_days: int
    hidden_size: int
    num_layers: int
    dropout: float
    learning_rate: float
    batch_size: int
    loss: str
    max_epochs: int
    patience: int
    readout: str  # "last": the state of the last day; "attention": also the weighted mean
    joint_horizons: bool  # one network with an output per horizon, instead of one per horizon
    head_hidden: int  # units of a hidden layer before the output; 0 = linear output
    residual: bool  # from the second layer on, each layer's input is added to its output
    bidirectional: bool  # each layer also reads the window backwards
    features: tuple[str, ...]  # input features next to the returns (forest.features.NAMES)
    input_scale: str  # "global": one scale for all stocks; "window": each window by its own std
    split_return: bool  # the daily return replaced by its two parts: overnight gap, intraday
    device: str | None = None  # None: use compute.device


@dataclass(frozen=True)
class TFTConfig:
    lookback_days: int
    hidden_size: int
    attention_heads: int
    lstm_layers: int  # of the encoder and decoder LSTM; 1 is the library's default
    hidden_continuous_size: int
    dropout: float
    learning_rate: float
    gradient_clip: float
    quantiles: tuple[float, ...]
    batch_size: int
    batches_per_epoch: int | None
    max_epochs: int
    patience: int
    num_workers: int
    features: tuple[str, ...]  # input features next to the returns (forest.features.NAMES)
    input_scale: str  # "global": one scale for all stocks; "window": each window by its own std
    device: str | None = None  # None: use compute.device


@dataclass(frozen=True)
class DeepARConfig:
    lookback_days: int
    hidden_size: int
    num_layers: int
    dropout: float
    learning_rate: float
    gradient_clip: float
    batch_size: int
    batches_per_epoch: int | None  # None: the whole training set at every epoch
    max_epochs: int
    patience: int
    num_workers: int
    cell: str  # recurrent cell: lstm or gru
    distribution: str  # of the daily return: normal or student_t
    features: tuple[str, ...]  # input features next to the returns (forest.features.NAMES)
    device: str | None = None  # None: use compute.device


@dataclass(frozen=True)
class NeuralProphetConfig:
    lookback_days: int
    ar_layers: tuple[int, ...]  # () = linear AR-Net
    learning_rate: float
    batch_size: int
    loss: str
    max_epochs: int
    patience: int
    newer_samples_weight: float
    features: tuple[str, ...]  # input features as lagged regressors (forest.features.NAMES)
    device: str | None = None  # None: use compute.device


@dataclass(frozen=True)
class ModelsConfig:
    global_: bool
    enabled: tuple[str, ...]
    regime_filter: str | None
    lstm: RecurrentConfig
    gru: RecurrentConfig
    tft: TFTConfig
    deepar: DeepARConfig
    neuralprophet: NeuralProphetConfig


@dataclass(frozen=True)
class TuningConfig:
    method: str  # optuna_tpe: Optuna with the TPE sampler
    objective: str  # information_coefficient on the validation years
    window: str  # walk-forward window of the folds used
    horizon_days: int
    years: tuple[int, ...]  # validation years of the folds used
    trials: int  # complete trials per model, the first is the current configuration
    top_rerun: int  # best trials repeated with extra_seeds, with the current configuration
    extra_seeds: tuple[int, ...]
    space: dict[str, dict[str, tuple]]  # model -> setting -> values tried


@dataclass(frozen=True)
class FeaturesConfig:
    volatility_days: int  # returns in the volatility
    momentum_days: int  # sessions of the momentum return
    volume_days: int  # sessions of the median volume and turnover
    screen_years: tuple[int, int]  # first and last year of the quick screen
    min_stocks: int  # days with fewer stocks are left out of the screen


@dataclass(frozen=True)
class StackingConfig:
    meta_model: str  # nnls: one non-negative weight per model, no intercept
    target: str  # cross_sectional: weights fitted on returns minus the day's average
    universe: str  # tradable: only the stocks the strategy can buy
    history: str  # previous_test_years: out-of-sample predictions of the earlier test years
    fallback: str  # mean: equal weights when there is nothing to learn from


@dataclass(frozen=True)
class CombinationsConfig:
    methods: tuple[str, ...]
    models: tuple[str, ...]
    mean: str
    stacking: StackingConfig


@dataclass(frozen=True)
class WindowConfig:
    kind: str
    years: int | None = None  # rolling: years of training + validation before the test year
    start: date | None = None  # expanding: first training day


@dataclass(frozen=True)
class WalkForwardConfig:
    first_test_year: int
    last_test_year: int
    validation_years: int
    gap_days: int


@dataclass(frozen=True)
class CostsConfig:
    commission_rate: float
    commission_min_eur: float
    commission_max_eur: float
    capital_gains_tax: float
    loss_carryforward_years: int
    financial_transaction_tax: float
    dividend_tax: float
    ftt_exempt: frozenset[str] = frozenset()  # tickers without Tobin tax: the ETFs

    def commission(self, value: float) -> float:
        """Broker commission for one order of `value` euros."""
        return min(
            max(self.commission_rate * value, self.commission_min_eur), self.commission_max_eur
        )

    def ftt(self, ticker: str) -> float:
        """Tobin tax rate on a purchase of `ticker`."""
        return 0.0 if ticker in self.ftt_exempt else self.financial_transaction_tax


@dataclass(frozen=True)
class BacktestConfig:
    side: str
    top_n: int
    rebalance: str
    execution: str
    sizing: str
    whole_shares: bool
    cash_rate: float
    prices: str
    windows: tuple[WindowConfig, ...]
    walk_forward: WalkForwardConfig
    retrain_every: str
    initial_capital_eur: float
    costs: CostsConfig
    risk_free_rate: float
    metrics: tuple[str, ...]


@dataclass(frozen=True)
class BaselinesConfig:
    benchmark: str
    equal_weight_rebalance: str
    momentum_lookback_days: int
    forecast: str


@dataclass(frozen=True)
class ComputeConfig:
    device: str
    seed: int


@dataclass(frozen=True)
class Config:
    data: DataConfig
    holdout: HoldoutConfig
    cleaning: CleaningConfig
    eligibility: EligibilityConfig
    target: TargetConfig
    models: ModelsConfig
    combinations: CombinationsConfig
    backtest: BacktestConfig
    baselines: BaselinesConfig
    compute: ComputeConfig
    tuning: TuningConfig
    features: FeaturesConfig


def _date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _recurrent(raw: dict[str, Any]) -> RecurrentConfig:
    return RecurrentConfig(
        lookback_days=int(raw["lookback_days"]),
        hidden_size=int(raw["hidden_size"]),
        num_layers=int(raw["num_layers"]),
        dropout=float(raw["dropout"]),
        learning_rate=float(raw["learning_rate"]),
        batch_size=int(raw["batch_size"]),
        loss=raw["loss"],
        max_epochs=int(raw["max_epochs"]),
        patience=int(raw["patience"]),
        readout=raw["readout"],
        joint_horizons=raw["joint_horizons"],
        head_hidden=int(raw["head_hidden"]),
        residual=raw["residual"],
        bidirectional=raw["bidirectional"],
        features=tuple(raw["features"] or ()),
        input_scale=raw["input_scale"],
        split_return=raw["split_return"],
        device=raw.get("device"),
    )


def _tuning(raw: dict[str, Any]) -> TuningConfig:
    return TuningConfig(
        method=raw["method"],
        objective=raw["objective"],
        window=raw["window"],
        horizon_days=int(raw["horizon_days"]),
        years=tuple(int(y) for y in raw["years"]),
        trials=int(raw["trials"]),
        top_rerun=int(raw["top_rerun"]),
        extra_seeds=tuple(int(s) for s in raw["extra_seeds"]),
        space={  # a list of layer sizes, like NeuralProphet's ar_layers, becomes a tuple
            model: {
                key: tuple(tuple(v) if isinstance(v, list) else v for v in values or ())
                for key, values in settings.items()
            }
            for model, settings in raw["space"].items()
        },
    )


def _features(raw: dict[str, Any]) -> FeaturesConfig:
    first, last = (int(y) for y in raw["screen"]["years"])
    return FeaturesConfig(
        volatility_days=int(raw["volatility_days"]),
        momentum_days=int(raw["momentum_days"]),
        volume_days=int(raw["volume_days"]),
        screen_years=(first, last),
        min_stocks=int(raw["screen"]["min_stocks"]),
    )


def _features_errors(cfg: Config) -> list[str]:
    fe = cfg.features
    errors = []
    if fe.volatility_days < 2 or min(fe.momentum_days, fe.volume_days) < 1:
        errors.append("features: volatility_days >= 2, the other windows >= 1")
    first, last = fe.screen_years
    # The screen must not see the years on which the networks are judged.
    if not cfg.data.start.year <= first <= last < min(cfg.tuning.years, default=0):
        errors.append("features.screen.years: from data.start to before the first tuning year")
    if fe.min_stocks < 2:
        errors.append("features.screen.min_stocks must be >= 2")
    return errors


def _combinations(raw: dict[str, Any]) -> CombinationsConfig:
    st = raw["stacking"]
    return CombinationsConfig(
        methods=tuple(raw["methods"]),
        models=tuple(raw["models"]),
        mean=raw["mean"],
        stacking=StackingConfig(
            meta_model=st["meta_model"],
            target=st["target"],
            universe=st["universe"],
            history=st["history"],
            fallback=st["fallback"],
        ),
    )


def _tft(raw: dict[str, Any]) -> TFTConfig:
    per_epoch = raw.get("batches_per_epoch")
    return TFTConfig(
        lookback_days=int(raw["lookback_days"]),
        hidden_size=int(raw["hidden_size"]),
        attention_heads=int(raw["attention_heads"]),
        lstm_layers=int(raw["lstm_layers"]),
        hidden_continuous_size=int(raw["hidden_continuous_size"]),
        dropout=float(raw["dropout"]),
        learning_rate=float(raw["learning_rate"]),
        gradient_clip=float(raw["gradient_clip"]),
        quantiles=tuple(float(q) for q in raw["quantiles"]),
        batch_size=int(raw["batch_size"]),
        batches_per_epoch=None if per_epoch is None else int(per_epoch),
        max_epochs=int(raw["max_epochs"]),
        patience=int(raw["patience"]),
        num_workers=int(raw["num_workers"]),
        features=tuple(raw["features"] or ()),
        input_scale=raw["input_scale"],
        device=raw.get("device"),
    )


def _tft_errors(t: TFTConfig) -> list[str]:
    errors = []
    if t.lookback_days < 2 or t.hidden_size < 1 or t.attention_heads < 1:
        errors.append("models.tft: lookback_days >= 2, hidden_size and attention_heads >= 1")
    if t.lstm_layers < 1 or t.hidden_continuous_size < 1:
        errors.append("models.tft: lstm_layers and hidden_continuous_size must be >= 1")
    if not 0 <= t.dropout < 1:
        errors.append("models.tft.dropout must be in [0, 1)")
    if t.learning_rate <= 0 or t.gradient_clip < 0:
        errors.append("models.tft: learning_rate > 0 and gradient_clip >= 0")
    q = t.quantiles
    if 0.5 not in q or list(q) != sorted(set(q)) or not all(0 < x < 1 for x in q):
        errors.append("models.tft.quantiles: increasing, in (0, 1), including 0.5 (the median)")
    if t.batch_size < 1 or (t.batches_per_epoch is not None and t.batches_per_epoch < 1):
        errors.append("models.tft: batch_size and batches_per_epoch must be >= 1")
    if t.max_epochs < 1 or t.patience < 1 or t.num_workers < 0:
        errors.append("models.tft: max_epochs, patience >= 1 and num_workers >= 0")
    errors += _features_list_errors("tft", t.features)
    if t.input_scale not in KNOWN_INPUT_SCALES:
        errors.append(f"models.tft.input_scale must be one of {sorted(KNOWN_INPUT_SCALES)}")
    if t.device is not None and t.device not in KNOWN_DEVICES:
        errors.append(f"models.tft.device must be null or one of {sorted(KNOWN_DEVICES)}")
    return errors


def _deepar(raw: dict[str, Any]) -> DeepARConfig:
    per_epoch = raw.get("batches_per_epoch")
    return DeepARConfig(
        lookback_days=int(raw["lookback_days"]),
        hidden_size=int(raw["hidden_size"]),
        num_layers=int(raw["num_layers"]),
        dropout=float(raw["dropout"]),
        learning_rate=float(raw["learning_rate"]),
        gradient_clip=float(raw["gradient_clip"]),
        batch_size=int(raw["batch_size"]),
        batches_per_epoch=None if per_epoch is None else int(per_epoch),
        max_epochs=int(raw["max_epochs"]),
        patience=int(raw["patience"]),
        num_workers=int(raw["num_workers"]),
        cell=raw["cell"],
        distribution=raw["distribution"],
        features=tuple(raw["features"] or ()),
        device=raw.get("device"),
    )


def _deepar_errors(d: DeepARConfig) -> list[str]:
    errors = []
    if d.lookback_days < 2 or d.hidden_size < 1 or d.num_layers < 1:
        errors.append("models.deepar: lookback_days >= 2, hidden_size and num_layers >= 1")
    if not 0 <= d.dropout < 1:
        errors.append("models.deepar.dropout must be in [0, 1)")
    if d.learning_rate <= 0 or d.gradient_clip < 0:
        errors.append("models.deepar: learning_rate > 0 and gradient_clip >= 0")
    if d.batch_size < 1 or (d.batches_per_epoch is not None and d.batches_per_epoch < 1):
        errors.append("models.deepar: batch_size and batches_per_epoch must be >= 1")
    if d.max_epochs < 1 or d.patience < 1 or d.num_workers < 0:
        errors.append("models.deepar: max_epochs, patience >= 1 and num_workers >= 0")
    if d.cell not in KNOWN_DEEPAR_CELLS:
        errors.append(f"models.deepar.cell must be one of {sorted(KNOWN_DEEPAR_CELLS)}")
    if d.distribution not in KNOWN_DISTRIBUTIONS:
        errors.append(f"models.deepar.distribution must be one of {sorted(KNOWN_DISTRIBUTIONS)}")
    errors += _features_list_errors("deepar", d.features)
    if d.device is not None and d.device not in KNOWN_DEVICES:
        errors.append(f"models.deepar.device must be null or one of {sorted(KNOWN_DEVICES)}")
    return errors


def _neuralprophet(raw: dict[str, Any]) -> NeuralProphetConfig:
    return NeuralProphetConfig(
        lookback_days=int(raw["lookback_days"]),
        ar_layers=tuple(int(x) for x in raw.get("ar_layers") or ()),
        learning_rate=float(raw["learning_rate"]),
        batch_size=int(raw["batch_size"]),
        loss=raw["loss"],
        max_epochs=int(raw["max_epochs"]),
        patience=int(raw["patience"]),
        newer_samples_weight=float(raw["newer_samples_weight"]),
        features=tuple(raw["features"] or ()),
        device=raw.get("device"),
    )


def _neuralprophet_errors(npc: NeuralProphetConfig) -> list[str]:
    errors = []
    if npc.lookback_days < 1 or any(n < 1 for n in npc.ar_layers):
        errors.append("models.neuralprophet: lookback_days and ar_layers sizes must be >= 1")
    if npc.learning_rate <= 0 or npc.batch_size < 1:
        errors.append("models.neuralprophet: learning_rate > 0 and batch_size >= 1")
    if npc.loss not in KNOWN_LOSSES:
        errors.append(f"models.neuralprophet.loss must be one of {sorted(KNOWN_LOSSES)}")
    if npc.max_epochs < 1 or npc.patience < 1:
        errors.append("models.neuralprophet: max_epochs and patience must be >= 1")
    if npc.newer_samples_weight < 1:
        errors.append("models.neuralprophet.newer_samples_weight must be >= 1")
    if npc.device is not None and npc.device not in KNOWN_DEVICES:
        errors.append(f"models.neuralprophet.device must be null or one of {sorted(KNOWN_DEVICES)}")
    errors += _features_list_errors("neuralprophet", npc.features)
    return errors


def _parse(raw: dict[str, Any]) -> Config:
    sections = ("data", "holdout", "cleaning", "eligibility", "target", "models", "backtest")
    d, h, cl, el, t, m, b = (raw[k] for k in sections)
    c = raw["compute"]
    costs = b["costs"]
    wf = b["walk_forward"]
    bl = raw["baselines"]
    return Config(
        data=DataConfig(
            source=d["source"],
            market=d["market"],
            listed_only=bool(d["listed_only"]),
            start=_date(d["start"]),
            end=_date(d.get("end")),
            min_median_turnover_eur=float(d["min_median_turnover_eur"]),
            price_column=d["price_column"],
            benchmark=d["benchmark"],
            etfs=tuple(str(x) for x in d.get("etfs") or ()),
        ),
        holdout=HoldoutConfig(
            start=_date(h["start"]), gap_days=int(h["gap_days"]), unseal_env=h["unseal_env"]
        ),
        cleaning=CleaningConfig(
            jump_threshold=float(cl["jump_threshold"]),
            spike_revert_days=int(cl["spike_revert_days"]),
            spike_revert_tolerance=float(cl["spike_revert_tolerance"]),
            split_ratio_min=float(cl["split_ratio_min"]),
            suspension_min_days=int(cl["suspension_min_days"]),
            review_top_jumps=int(cl["review_top_jumps"]),
        ),
        eligibility=EligibilityConfig(
            liquidity_window_days=int(el["liquidity_window_days"]),
            min_history_days=int(el["min_history_days"]),
        ),
        target=TargetConfig(
            kind=t["kind"], horizons_days=tuple(int(x) for x in t["horizons_days"])
        ),
        models=ModelsConfig(
            global_=bool(m["global"]),
            enabled=tuple(m["enabled"]),
            regime_filter=m.get("regime_filter"),
            lstm=_recurrent(m["lstm"]),
            gru=_recurrent(m["gru"]),
            tft=_tft(m["tft"]),
            deepar=_deepar(m["deepar"]),
            neuralprophet=_neuralprophet(m["neuralprophet"]),
        ),
        combinations=_combinations(raw["combinations"]),
        backtest=BacktestConfig(
            side=b["side"],
            top_n=int(b["top_n"]),
            rebalance=b["rebalance"],
            execution=b["execution"],
            sizing=b["sizing"],
            whole_shares=bool(b["whole_shares"]),
            cash_rate=float(b["cash_rate"]),
            prices=b["prices"],
            windows=tuple(
                WindowConfig(kind=w["kind"], years=w.get("years"), start=_date(w.get("start")))
                for w in b["windows"]
            ),
            walk_forward=WalkForwardConfig(
                first_test_year=int(wf["first_test_year"]),
                last_test_year=int(wf["last_test_year"]),
                validation_years=int(wf["validation_years"]),
                gap_days=int(wf["gap_days"]),
            ),
            retrain_every=b["retrain_every"],
            initial_capital_eur=float(b["initial_capital_eur"]),
            costs=CostsConfig(
                commission_rate=float(costs["commission_rate"]),
                commission_min_eur=float(costs["commission_min_eur"]),
                commission_max_eur=float(costs["commission_max_eur"]),
                capital_gains_tax=float(costs["capital_gains_tax"]),
                loss_carryforward_years=int(costs["loss_carryforward_years"]),
                financial_transaction_tax=float(costs["financial_transaction_tax"]),
                dividend_tax=float(costs["dividend_tax"]),
                ftt_exempt=frozenset(str(x) for x in d.get("etfs") or ()),  # ETF: no Tobin tax
            ),
            risk_free_rate=float(b["risk_free_rate"]),
            metrics=tuple(b["metrics"]),
        ),
        baselines=BaselinesConfig(
            benchmark=bl["benchmark"],
            equal_weight_rebalance=bl["equal_weight_rebalance"],
            momentum_lookback_days=int(bl["momentum_lookback_days"]),
            forecast=bl["forecast"],
        ),
        compute=ComputeConfig(device=c["device"], seed=int(c["seed"])),
        tuning=_tuning(raw["tuning"]),
        features=_features(raw["features"]),
    )


def _features_list_errors(name: str, features: tuple[str, ...]) -> list[str]:
    """Errors in the input features of models.<name>: distinct names of forest.features.NAMES."""
    from forest.features import NAMES  # imported here: forest.features reads this module

    if not set(features) <= set(NAMES) or len(set(features)) != len(features):
        return [f"models.{name}.features: a list of distinct names among {list(NAMES)}"]
    return []


def _recurrent_errors(name: str, rnn: RecurrentConfig) -> list[str]:
    """Errors in the settings of one recurrent model (models.lstm, models.gru)."""
    errors = []
    if rnn.lookback_days < 2 or rnn.hidden_size < 1 or rnn.num_layers < 1:
        errors.append(f"models.{name}: lookback_days >= 2, hidden_size and num_layers >= 1")
    if not 0 <= rnn.dropout < 1:
        errors.append(f"models.{name}.dropout must be in [0, 1)")
    if rnn.learning_rate <= 0 or rnn.batch_size < 1:
        errors.append(f"models.{name}: learning_rate > 0 and batch_size >= 1")
    if rnn.loss not in KNOWN_LOSSES:
        errors.append(f"models.{name}.loss must be one of {sorted(KNOWN_LOSSES)}")
    if rnn.max_epochs < 1 or rnn.patience < 1:
        errors.append(f"models.{name}: max_epochs and patience must be >= 1")
    if rnn.device is not None and rnn.device not in KNOWN_DEVICES:
        errors.append(f"models.{name}.device must be null or one of {sorted(KNOWN_DEVICES)}")
    if rnn.readout not in KNOWN_READOUTS:
        errors.append(f"models.{name}.readout must be one of {sorted(KNOWN_READOUTS)}")
    if not isinstance(rnn.joint_horizons, bool):
        errors.append(f"models.{name}.joint_horizons must be true or false")
    if rnn.head_hidden < 0:
        errors.append(f"models.{name}.head_hidden must be >= 0")
    if not isinstance(rnn.residual, bool):
        errors.append(f"models.{name}.residual must be true or false")
    if not isinstance(rnn.bidirectional, bool):
        errors.append(f"models.{name}.bidirectional must be true or false")
    elif rnn.bidirectional and rnn.residual:
        errors.append(f"models.{name}: bidirectional and residual cannot both be true")
    errors += _features_list_errors(name, rnn.features)
    if rnn.input_scale not in KNOWN_INPUT_SCALES:
        errors.append(f"models.{name}.input_scale must be one of {sorted(KNOWN_INPUT_SCALES)}")
    if not isinstance(rnn.split_return, bool):
        errors.append(f"models.{name}.split_return must be true or false")
    elif rnn.split_return and rnn.input_scale == "window":
        errors.append(f"models.{name}: split_return needs input_scale global")
    return errors


def _tuning_errors(cfg: Config) -> list[str]:
    tu, wf = cfg.tuning, cfg.backtest.walk_forward
    errors = []
    if tu.method not in KNOWN_TUNING_METHODS:
        errors.append(f"tuning.method must be one of {sorted(KNOWN_TUNING_METHODS)}")
    if tu.objective not in KNOWN_TUNING_OBJECTIVES:
        errors.append(f"tuning.objective must be one of {sorted(KNOWN_TUNING_OBJECTIVES)}")
    if tu.window not in {w.kind for w in cfg.backtest.windows}:
        errors.append("tuning.window must be one of the backtest.windows")
    if tu.horizon_days not in cfg.target.horizons_days:
        errors.append("tuning.horizon_days must be one of target.horizons_days")
    first, last = wf.first_test_year - wf.validation_years, wf.last_test_year - wf.validation_years
    if not tu.years or len(set(tu.years)) != len(tu.years):
        errors.append("tuning.years must list distinct validation years")
    elif not all(first <= y <= last for y in tu.years):
        errors.append(f"tuning.years: validation years of the walk-forward, {first} to {last}")
    if tu.trials < 1 or tu.top_rerun < 0:
        errors.append("tuning: trials >= 1 and top_rerun >= 0")
    if len(set(tu.extra_seeds)) != len(tu.extra_seeds) or cfg.compute.seed in tu.extra_seeds:
        errors.append("tuning.extra_seeds must be distinct and differ from compute.seed")
    for model, settings in tu.space.items():
        if model not in TUNABLE_MODELS:
            errors.append(f"tuning.space.{model}: only {', '.join(TUNABLE_MODELS)}")
            continue
        base = getattr(cfg.models, model)
        names = {f.name for f in fields(base)} - {"device"}
        for key, values in settings.items():
            where = f"tuning.space.{model}.{key}"
            if key not in names:
                errors.append(f"{where}: not a setting of models.{model}")
                continue
            current = getattr(base, key)
            if not values or not all(_kind(v) is _kind(current) for v in values):
                errors.append(f"{where}: values like the current one, {current} (0.0003, not 3e-4)")
            elif current not in values:
                errors.append(f"{where} must include the current value {current}")
            else:
                for v in values:
                    params = replace(base, **{key: v})
                    if model in RECURRENT_MODELS:
                        errors += _recurrent_errors(model, params)
                    elif model == "deepar":
                        errors += _deepar_errors(params)
                    elif model == "tft":
                        errors += _tft_errors(params)
                    else:
                        errors += _neuralprophet_errors(params)
    return errors


def _kind(value: Any) -> type:
    """Integers and floats are one kind. In YAML 3e-4 is text, not a number."""
    return float if isinstance(value, int | float) and not isinstance(value, bool) else type(value)


def validate(cfg: Config) -> None:
    """Raise ConfigError if the configuration breaks one of the agreed rules."""
    errors: list[str] = []

    if cfg.data.end is not None and cfg.data.end <= cfg.data.start:
        errors.append("data.end must be after data.start")
    if cfg.holdout.start <= cfg.data.start:
        errors.append("holdout.start must be after data.start")
    horizons = cfg.target.horizons_days
    if not horizons or min(horizons) < 1:
        errors.append("target.horizons_days must be a non-empty list of values >= 1")
    elif len(set(horizons)) != len(horizons):
        errors.append("target.horizons_days must not contain duplicates")
    if cfg.target.kind not in KNOWN_TARGETS:
        errors.append(f"unknown target.kind: {cfg.target.kind}")

    if cfg.holdout.gap_days < 0:
        errors.append("holdout.gap_days must be >= 0")
    if not cfg.holdout.unseal_env:
        errors.append("holdout.unseal_env must name an environment variable")

    cl = cfg.cleaning
    if cl.jump_threshold <= 0:
        errors.append("cleaning.jump_threshold must be > 0")
    if cl.spike_revert_days < 1:
        errors.append("cleaning.spike_revert_days must be >= 1")
    if not 0 < cl.spike_revert_tolerance < cl.jump_threshold:
        errors.append("cleaning.spike_revert_tolerance must be in (0, jump_threshold)")
    if cl.split_ratio_min <= 1 + cl.jump_threshold:
        errors.append("cleaning.split_ratio_min must exceed 1 + jump_threshold")
    if cl.suspension_min_days < 1:
        errors.append("cleaning.suspension_min_days must be >= 1")
    el = cfg.eligibility
    if el.liquidity_window_days < 1 or el.min_history_days < 1:
        errors.append("eligibility windows must be >= 1 day")

    unknown_models = set(cfg.models.enabled) - KNOWN_MODELS
    if unknown_models:
        errors.append(f"unknown models: {sorted(unknown_models)}")
    for name in RECURRENT_MODELS:
        errors += _recurrent_errors(name, getattr(cfg.models, name))
    if cfg.compute.device not in KNOWN_DEVICES:
        errors.append(f"compute.device must be one of {sorted(KNOWN_DEVICES)}")
    errors += _tft_errors(cfg.models.tft)
    errors += _deepar_errors(cfg.models.deepar)
    errors += _neuralprophet_errors(cfg.models.neuralprophet)
    errors += _tuning_errors(cfg)
    errors += _features_errors(cfg)
    cb = cfg.combinations
    unknown_combos = set(cb.methods) - KNOWN_COMBINATIONS
    if unknown_combos:
        errors.append(f"unknown combinations: {sorted(unknown_combos)}")
    if len(cb.models) < 2 or len(set(cb.models)) != len(cb.models):
        errors.append("combinations.models must list at least 2 different models")
    not_enabled = set(cb.models) - set(cfg.models.enabled)
    if not_enabled:
        errors.append(f"combinations.models not in models.enabled: {sorted(not_enabled)}")
    st = cb.stacking
    for name, value, known in (
        ("mean", cb.mean, KNOWN_MEAN),
        ("stacking.meta_model", st.meta_model, KNOWN_META_MODELS),
        ("stacking.target", st.target, KNOWN_STACKING_TARGETS),
        ("stacking.universe", st.universe, KNOWN_STACKING_UNIVERSES),
        ("stacking.history", st.history, KNOWN_STACKING_HISTORY),
        ("stacking.fallback", st.fallback, KNOWN_STACKING_FALLBACK),
    ):
        if value not in known:
            errors.append(f"combinations.{name} must be one of {sorted(known)}")

    bt = cfg.backtest
    if bt.side != "long_only":
        errors.append("backtest.side: only long_only is supported")
    if bt.top_n < 1:
        errors.append("backtest.top_n must be >= 1")
    if bt.rebalance not in KNOWN_REBALANCE:
        errors.append(f"backtest.rebalance must be one of {sorted(KNOWN_REBALANCE)}")
    if bt.initial_capital_eur <= 0:
        errors.append("backtest.initial_capital_eur must be > 0")
    for name, value, known in (
        ("execution", bt.execution, KNOWN_EXECUTION),
        ("sizing", bt.sizing, KNOWN_SIZING),
        ("prices", bt.prices, KNOWN_PRICES),
    ):
        if value not in known:
            errors.append(f"backtest.{name} must be one of {sorted(known)}")
    if not bt.whole_shares:
        errors.append("backtest.whole_shares: only whole shares are supported")
    if bt.cash_rate != 0:
        errors.append("backtest.cash_rate: only 0 is supported")
    for w in bt.windows:
        if w.kind not in KNOWN_WINDOWS:
            errors.append(f"unknown window kind: {w.kind}")
        if w.kind == "rolling" and (w.years is None or w.years <= bt.walk_forward.validation_years):
            errors.append("rolling window needs years > walk_forward.validation_years")
        if w.kind == "expanding" and (w.start is None or w.start < cfg.data.start):
            errors.append("expanding window needs a start on or after data.start")
    wf = bt.walk_forward
    if wf.first_test_year > wf.last_test_year:
        errors.append("walk_forward.first_test_year must be <= last_test_year")
    if wf.last_test_year >= cfg.holdout.start.year:
        errors.append("walk_forward.last_test_year must be before the holdout")
    if wf.first_test_year - wf.validation_years <= cfg.data.start.year:
        errors.append("walk_forward.first_test_year leaves no training data")
    if wf.validation_years < 1:
        errors.append("walk_forward.validation_years must be >= 1")
    if horizons and wf.gap_days < max(horizons):
        errors.append("walk_forward.gap_days must be >= the longest horizon")
    co = bt.costs
    if not 0 <= co.commission_rate < 1:
        errors.append("costs.commission_rate must be in [0, 1)")
    if co.commission_min_eur > co.commission_max_eur:
        errors.append("costs.commission_min_eur must be <= commission_max_eur")
    for name in ("capital_gains_tax", "financial_transaction_tax", "dividend_tax"):
        if not 0 <= getattr(co, name) < 1:
            errors.append(f"costs.{name} must be in [0, 1)")
    if co.loss_carryforward_years < 0:
        errors.append("costs.loss_carryforward_years must be >= 0")

    bl = cfg.baselines
    for name, value, known in (
        ("benchmark", bl.benchmark, KNOWN_BENCHMARK),
        ("equal_weight_rebalance", bl.equal_weight_rebalance, KNOWN_EW_REBALANCE),
        ("forecast", bl.forecast, KNOWN_FORECAST_BASELINES),
    ):
        if value not in known:
            errors.append(f"baselines.{name} must be one of {sorted(known)}")
    if bl.momentum_lookback_days < 1:
        errors.append("baselines.momentum_lookback_days must be >= 1")

    if errors:
        raise ConfigError("; ".join(errors))


def load_config(path: str | Path | None = None) -> Config:
    """Load a YAML config (default: configs/default.yaml) and validate it."""
    path = Path(path) if path is not None else CONFIG_DIR / "default.yaml"
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    cfg = _parse(raw)
    validate(cfg)
    return cfg


def result_settings(params: Any, features: FeaturesConfig | None = None) -> dict[str, Any]:
    """The settings of a model that identify its results: every field but the device, with
    the architecture variants of VARIANTS_OFF only when they are switched on. With input
    features switched on, also the windows of `features`, which change their values."""
    out = {
        k: v
        for k, v in asdict(params).items()
        if k != "device" and not (k in VARIANTS_OFF and VARIANTS_OFF[k] == v)
    }
    if features is not None and out.get("features"):
        out["feature_windows"] = {k: v for k, v in asdict(features).items() if k.endswith("_days")}
    return out
