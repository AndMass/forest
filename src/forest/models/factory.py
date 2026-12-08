"""One forecaster of any model, as the tuning (tune_model.py) and the variant comparison
(compare_variant.py) train them: one per settings and seed."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from forest.config import Config


def make_forecaster(
    model: str,
    params: Any,
    cfg: Config,
    device: str,
    seed: int,
    on_epoch: Callable[[dict], None] | None = None,
    networks: Path | None = None,
):
    """A forecaster of `model` with the settings `params`. DeepAR and TFT predict every
    horizon up to target.max_horizon with one network, as in run_model.py. `networks` is
    where LSTM and GRU keep a network shared by the horizons (joint_horizons)."""
    if cfg.target.kind != "close_price" and model not in ("lstm", "gru"):
        raise ValueError(f"{model}: target {cfg.target.kind} only for LSTM and GRU for now")
    if model == "neuralprophet":
        from forest.models.neural_prophet import NeuralProphetForecaster

        return NeuralProphetForecaster(params, device, seed, on_epoch, cfg.features)
    if model == "deepar":
        from forest.models.deepar import DeepARForecaster

        pred_len = cfg.target.max_horizon
        return DeepARForecaster(
            params, pred_len, device, seed, on_epoch=on_epoch, features=cfg.features
        )
    if model == "tft":
        from forest.models.tft import TFTForecaster

        pred_len, fe = cfg.target.max_horizon, cfg.features
        return TFTForecaster(params, pred_len, device, seed, on_epoch=on_epoch, features=fe)
    from forest.models.recurrent import RecurrentForecaster

    horizons = cfg.target.horizons_days
    return RecurrentForecaster(
        params, model, device, seed, on_epoch, horizons, networks, cfg.features, cfg.target.kind
    )
